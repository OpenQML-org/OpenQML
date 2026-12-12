"""Modern AI ecosystem integration for quantum-inspired tensor-network and unitary adapters.

Provides native PyTorch ``nn.Module`` layers and PEFT-style model surgery utilities designed
to drop directly into pretrained foundation models (Transformers, ViTs, Diffusion models,
and custom PyTorch architectures) without requiring external framework dependencies:

- ``MPOLinear``: Matrix Product Operator (Tensor-Train) linear layer with exact TT-SVD
  compression from any pretrained ``nn.Linear`` (``MPOLinear.from_linear``) and zero-overhead
  reconstruction (``to_linear``).
- ``MPOLoRALinear``: Tensor-network low-rank adaptation (MPO-LoRA) wrapping any ``nn.Linear``
  with exact zero-initialization, parameter-efficient high-effective-rank updates, and exact
  in-place ``merge()`` / ``unmerge()``.
- ``ButterflyOFTLinear``: Quantum-circuit butterfly orthogonal fine-tuning (BOFT) applying a
  depth-``log(B)`` Givens-rotation orthogonal operator ``R(theta) in SO(d_out)`` that strictly
  preserves pretrained singular values and hyperspherical energy, with ``O(d log B)`` forward
  execution and exact in-place ``merge()`` / ``unmerge()``.
- Model surgery & checkpointing: ``inject_quantum_adapters``, ``merge_quantum_adapters``,
  ``unmerge_quantum_adapters``, ``compress_linear_layers``, ``extract_adapter_state_dict``,
  ``load_adapter_state_dict``, ``save_quantum_adapter``, ``load_quantum_adapter``, and
  ``adapter_summary``.

All PyTorch imports are strictly lazy so importing OpenQML never eagerly loads ``torch``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..errors import MissingDependencyError, ValidationError

AdapterMethod = Literal["mpo_lora", "butterfly_oft"]


def _import_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for OpenQML modern AI ecosystem adapters. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_finite_float(value: Any, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        or not isinstance(value, (int, float, np.number))
        or not math.isfinite(float(value))
    ):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    return float(value)


def factorize_dimension(dim: int, n_modes: int | None = None) -> tuple[int, ...]:
    """Compute a balanced tensor-mode factorization with minimal padding for ``dim``.

    Returns a tuple of ``n_modes`` positive integers whose product is ``>= dim``.
    When ``dim`` admits an exact balanced factorization (e.g. 64, 128, 256, 512, 768,
    1024, 2048, 3072, 4096, 11008), the product equals ``dim`` with zero padding.
    """
    d = _validate_positive_int(dim, "dim", minimum=1)
    if n_modes is None:
        if d <= 8:
            modes = 1
        elif d <= 64:
            modes = 2
        elif d <= 1024:
            modes = 3
        else:
            modes = 4
    else:
        modes = _validate_positive_int(n_modes, "n_modes", minimum=1)

    if modes == 1:
        return (d,)

    def _balanced_exact(target: int, k: int) -> tuple[int, ...] | None:
        if k == 1:
            return (target,)
        root = max(2, int(round(target ** (1.0 / k))))
        best: tuple[int, ...] | None = None
        best_spread = float("inf")
        # Search divisors near target**(1/k)
        limit = int(math.isqrt(target)) + 1
        divisors: list[int] = []
        for cand in range(2, min(limit, target) + 1):
            if target % cand == 0:
                divisors.append(cand)
                other = target // cand
                if other != cand and other < target:
                    divisors.append(other)
        divisors.sort(key=lambda x: abs(x - root))
        for first in divisors[:16]:
            rest = _balanced_exact(target // first, k - 1)
            if rest is not None:
                tup = tuple(sorted((first,) + rest))
                spread = tup[-1] / max(1, tup[0])
                if spread < best_spread:
                    best_spread = spread
                    best = tup
                    if spread <= 2.0:
                        break
        return best

    # Try exact factorization first; if prime / imbalanced, search small padded integers
    exact = _balanced_exact(d, modes)
    if exact is not None and exact[-1] / max(1, exact[0]) <= 4.0:
        return exact

    best_dims: tuple[int, ...] | None = exact
    best_score = (0, exact[-1] / max(1, exact[0])) if exact is not None else (10**9, 10**9)
    max_pad = max(16, min(256, d // 8 + 4))
    for pad in range(1, max_pad + 1):
        cand_dims = _balanced_exact(d + pad, modes)
        if cand_dims is not None:
            spread = cand_dims[-1] / max(1, cand_dims[0])
            score = (pad / max(1, d) * 10.0 + spread, pad)
            if best_dims is None or (
                (pad == 0 or spread <= 3.0)
                and score < (best_score[0] / max(1, d) * 10.0 + best_score[1], best_score[0])
            ):
                best_dims = cand_dims
                best_score = (pad, spread)
                if spread <= 2.0:
                    break

    if best_dims is not None:
        return best_dims

    # Fallback: ceiling-root uniform grid
    side = max(2, int(math.ceil(d ** (1.0 / modes))))
    dims = [side] * modes
    while len(dims) > 1 and math.prod(dims[:-1]) * max(1, dims[-1] - 1) >= d:
        dims[-1] -= 1
        dims.sort()
    return tuple(dims)


def _auto_mode_count(in_features: int, out_features: int, n_modes: int | None) -> int:
    if n_modes is not None:
        return _validate_positive_int(n_modes, "n_modes", minimum=1)
    geom = math.sqrt(float(in_features) * float(out_features))
    if geom <= 8.0:
        return 1
    if geom <= 64.0:
        return 2
    if geom <= 1024.0:
        return 3
    return 4


def _tt_svd_decompose(
    weight: np.ndarray,
    out_dims: tuple[int, ...],
    in_dims: tuple[int, ...],
    bond_dim: int,
) -> list[np.ndarray]:
    """Exact left-to-right TT-SVD decomposition into 4-index MPO cores."""
    n_modes = len(out_dims)
    out_tot = int(math.prod(out_dims))
    in_tot = int(math.prod(in_dims))
    w_pad = np.zeros((out_tot, in_tot), dtype=np.float64)
    w_pad[: weight.shape[0], : weight.shape[1]] = np.asarray(weight, dtype=np.float64)

    tensor = w_pad.reshape(out_dims + in_dims)
    perm: list[int] = []
    for k in range(n_modes):
        perm.extend((k, n_modes + k))
    cur = np.transpose(tensor, perm)

    cores: list[np.ndarray] = []
    r_prev = 1
    for k in range(n_modes - 1):
        d_k = out_dims[k] * in_dims[k]
        mat = cur.reshape(r_prev * d_k, -1)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        r_next = min(bond_dim, int(s.shape[0]))
        u = u[:, :r_next]
        s = s[:r_next]
        vt = vt[:r_next, :]
        cores.append(u.reshape(r_prev, out_dims[k], in_dims[k], r_next))
        cur = s[:, None] * vt
        r_prev = r_next
    cores.append(cur.reshape(r_prev, out_dims[-1], in_dims[-1], 1))
    return cores


def _mpo_bond_schedule(
    out_dims: tuple[int, ...],
    in_dims: tuple[int, ...],
    bond_dim: int,
) -> tuple[int, ...]:
    """Compute valid MPO bond dimensions (1, r_1, ..., r_{L-1}, 1) bounded by exact ranks."""
    n_modes = len(out_dims)
    bonds = [1]
    left_prod = 1
    right_prod = int(math.prod(out_dims) * math.prod(in_dims))
    for k in range(n_modes - 1):
        local_dim = out_dims[k] * in_dims[k]
        left_prod *= local_dim
        right_prod //= local_dim
        bonds.append(min(bond_dim, left_prod, right_prod))
    bonds.append(1)
    return tuple(bonds)


_MPO_MATERIALIZE_MAX_ELEMENTS = 16_777_216
_MPO_BLAS_EFFICIENCY_FACTOR = 1.5
_BUTTERFLY_BLOCK_MATRIX_MAX_SIZE = 32


def _estimate_mpo_contraction_flops(
    n_rows: int,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
) -> tuple[int, int]:
    """Return exact ``(flops_materialize_linear, flops_factorized)`` estimates."""
    left_prod = out_dims[0] * in_dims[0]
    flops_materialize = 0
    for core, o_k, i_k in zip(cores[1:], out_dims[1:], in_dims[1:], strict=True):
        r_k = int(core.shape[0])
        r_next = int(core.shape[3])
        flops_materialize += 2 * left_prod * r_k * o_k * i_k * r_next
        left_prod *= o_k * i_k
    flops_path_a = flops_materialize + 2 * n_rows * in_features * out_features

    out_prod = 1
    rem_in = int(math.prod(in_dims))
    flops_path_b = 0
    for core, o_k, i_k in zip(cores, out_dims, in_dims, strict=True):
        r_k = int(core.shape[0])
        r_next = int(core.shape[3])
        next_rem = rem_in // i_k
        flops_path_b += 2 * n_rows * out_prod * next_rem * r_k * i_k * o_k * r_next
        out_prod *= o_k
        rem_in = next_rem

    return flops_path_a, flops_path_b


def _should_materialize_mpo(
    n_rows: int,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
) -> bool:
    """Select between compact dense materialization + BLAS ``F.linear`` and factorized contraction."""
    if n_rows <= 0 or in_features * out_features > _MPO_MATERIALIZE_MAX_ELEMENTS:
        return False
    flops_a, flops_b = _estimate_mpo_contraction_flops(
        n_rows, cores, in_dims, out_dims, in_features, out_features
    )
    return float(flops_a) <= _MPO_BLAS_EFFICIENCY_FACTOR * float(flops_b)


def _select_smallest_core_index(cores: Sequence[Any]) -> int:
    best_idx = 0
    best_numel = int(cores[0].numel())
    for idx in range(1, len(cores)):
        n = int(cores[idx].numel())
        if n < best_numel:
            best_numel = n
            best_idx = idx
    return best_idx


def _contract_mpo_forward_factorized(
    x: Any,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    *,
    scale: float = 1.0,
    in_padded: int | None = None,
    out_padded: int | None = None,
    scale_core_idx: int | None = None,
) -> Any:
    """Zero-permute contiguous MPO contraction keeping the batch dimension innermost."""
    torch, _, F = _import_torch()
    batch_shape = x.shape[:-1]
    n_rows = int(math.prod(batch_shape)) if batch_shape else 1
    in_pad = int(math.prod(in_dims)) if in_padded is None else in_padded
    out_pad = int(math.prod(out_dims)) if out_padded is None else out_padded

    h = x.reshape(n_rows, in_features)
    if in_pad > in_features:
        h = F.pad(h, (0, in_pad - in_features))
    # Place batch innermost once so every mode contraction is a contiguous view + mm/bmm
    h = h.transpose(0, 1).contiguous()

    s_idx = -1
    if scale != 1.0:
        s_idx = _select_smallest_core_index(cores) if scale_core_idx is None else scale_core_idx

    out_prod = 1
    rem_in = in_pad
    for k, (core, o_k, i_k) in enumerate(zip(cores, out_dims, in_dims, strict=True)):
        c = (
            core
            if core.dtype == h.dtype and core.device == h.device
            else core.to(device=h.device, dtype=h.dtype)
        )
        if k == s_idx:
            c = c * scale
        r_k = int(c.shape[0])
        r_next = int(c.shape[3])
        next_rem = rem_in // i_k
        c_2d = c.permute(1, 3, 0, 2).reshape(o_k * r_next, r_k * i_k)
        if out_prod == 1:
            h = torch.mm(c_2d, h.reshape(r_k * i_k, next_rem * n_rows))
        else:
            h = torch.bmm(
                c_2d.unsqueeze(0).expand(out_prod, -1, -1),
                h.reshape(out_prod, r_k * i_k, next_rem * n_rows),
            )
        out_prod *= o_k
        rem_in = next_rem

    y = h.reshape(out_pad, n_rows)
    if out_pad > out_features:
        y = y[:out_features, :]
    return y.transpose(0, 1).contiguous().reshape(*batch_shape, out_features)


def _contract_mpo_forward_materialize(
    x: Any,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    *,
    scale: float = 1.0,
    scale_core_idx: int | None = None,
    interleaved_shape: tuple[int, ...] | None = None,
    perm: tuple[int, ...] | None = None,
) -> Any:
    """Materialize compact MPO cores into ``(out_features, in_features)`` and run BLAS ``F.linear``."""
    _, _, F = _import_torch()
    weight = _materialize_mpo_weight(
        cores,
        in_dims,
        out_dims,
        in_features,
        out_features,
        dtype=x.dtype,
        device=x.device,
        scale=scale,
        scale_core_idx=scale_core_idx,
        interleaved_shape=interleaved_shape,
        perm=perm,
    )
    return F.linear(x, weight)


def _contract_mpo_forward(
    x: Any,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    *,
    scale: float = 1.0,
    in_padded: int | None = None,
    out_padded: int | None = None,
    scale_core_idx: int | None = None,
    interleaved_shape: tuple[int, ...] | None = None,
    perm: tuple[int, ...] | None = None,
) -> Any:
    """Adaptive FLOP-optimal MPO contraction supporting arbitrary leading batch/sequence dims."""
    if x.ndim < 1 or int(x.shape[-1]) != in_features:
        raise ValidationError(
            f"Expected input with last dimension {in_features}; got shape {tuple(x.shape)}."
        )
    batch_shape = x.shape[:-1]
    n_rows = int(math.prod(batch_shape)) if batch_shape else 1
    if _should_materialize_mpo(n_rows, cores, in_dims, out_dims, in_features, out_features):
        return _contract_mpo_forward_materialize(
            x,
            cores,
            in_dims,
            out_dims,
            in_features,
            out_features,
            scale=scale,
            scale_core_idx=scale_core_idx,
            interleaved_shape=interleaved_shape,
            perm=perm,
        )
    return _contract_mpo_forward_factorized(
        x,
        cores,
        in_dims,
        out_dims,
        in_features,
        out_features,
        scale=scale,
        in_padded=in_padded,
        out_padded=out_padded,
        scale_core_idx=scale_core_idx,
    )


def _materialize_mpo_weight(
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    *,
    dtype: Any = None,
    device: Any = None,
    scale: float = 1.0,
    scale_core_idx: int | None = None,
    interleaved_shape: tuple[int, ...] | None = None,
    perm: tuple[int, ...] | None = None,
) -> Any:
    """Materialize the dense ``(out_features, in_features)`` weight matrix via a 2D BLAS ``mm`` chain."""
    torch, _, _ = _import_torch()
    target_dtype = cores[0].dtype if dtype is None else dtype
    target_device = cores[0].device if device is None else device

    s_idx = -1
    if scale != 1.0:
        s_idx = _select_smallest_core_index(cores) if scale_core_idx is None else scale_core_idx

    c0 = cores[0]
    if c0.dtype != target_dtype or c0.device != target_device:
        c0 = c0.to(device=target_device, dtype=target_dtype)
    if s_idx == 0:
        c0 = c0 * scale
    left_prod = out_dims[0] * in_dims[0]
    acc = c0.reshape(left_prod, int(c0.shape[3]))

    for k, (core, o_k, i_k) in enumerate(
        zip(cores[1:], out_dims[1:], in_dims[1:], strict=True), start=1
    ):
        c = (
            core
            if core.dtype == target_dtype and core.device == target_device
            else core.to(device=target_device, dtype=target_dtype)
        )
        if k == s_idx:
            c = c * scale
        r_k = int(c.shape[0])
        r_next = int(c.shape[3])
        acc = torch.mm(acc, c.reshape(r_k, o_k * i_k * r_next))
        left_prod *= o_k * i_k
        acc = acc.reshape(left_prod, r_next)

    n_modes = len(out_dims)
    out_padded = int(math.prod(out_dims))
    in_padded = int(math.prod(in_dims))
    if n_modes > 1:
        interleaved = (
            interleaved_shape
            if interleaved_shape is not None
            else tuple(d for pair in zip(out_dims, in_dims, strict=True) for d in pair)
        )
        mode_perm = (
            perm
            if perm is not None
            else tuple(range(0, 2 * n_modes, 2)) + tuple(range(1, 2 * n_modes, 2))
        )
        dense = acc.reshape(interleaved).permute(mode_perm).reshape(out_padded, in_padded)
    else:
        dense = acc.reshape(out_padded, in_padded)
    if out_padded > out_features or in_padded > in_features:
        return dense[:out_features, :in_features].contiguous()
    return dense.contiguous()


def _build_butterfly_block_matrices(
    stage_angles: Sequence[Any],
    block_size: int,
    *,
    device: Any,
    dtype: Any,
    inverse: bool = False,
) -> Any:
    """Fuse butterfly Givens stages into batched ``(num_blocks, B, B)`` SO(B) block matrices."""
    torch, _, _ = _import_torch()
    n_blocks = int(stage_angles[0].shape[0])
    # Assemble in float32 under low-precision AMP to preserve exact SO(B) orthogonality
    work_dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
    blocks = (
        torch.eye(block_size, device=device, dtype=work_dtype)
        .unsqueeze(0)
        .expand(n_blocks, block_size, block_size)
    )
    for stage_idx, theta in enumerate(stage_angles):
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        ang = theta.to(device=device, dtype=work_dtype).unsqueeze(1)
        c = torch.cos(ang)
        s = torch.sin(ang)
        view = blocks.reshape(n_blocks, block_size, groups, 2, stride)
        m0 = view[:, :, :, 0, :]
        m1 = view[:, :, :, 1, :]
        n0 = c * m0 - s * m1
        n1 = s * m0 + c * m1
        blocks = torch.stack((n0, n1), dim=-2).reshape(n_blocks, block_size, block_size)
    if inverse:
        blocks = blocks.transpose(-1, -2)
    return blocks.to(dtype=dtype) if blocks.dtype != dtype else blocks


def _apply_butterfly_orthogonal(
    x: Any,
    stage_angles: Sequence[Any],
    block_size: int,
    *,
    inverse: bool = False,
) -> Any:
    """Apply an exact special-orthogonal butterfly Givens-rotation circuit along the last dim."""
    torch, _, _ = _import_torch()
    dim = x.shape[-1]
    n_blocks = dim // block_size
    if n_blocks == 0 or not stage_angles:
        return x

    if (
        not getattr(x, "is_meta", False)
        and x.dtype != torch.float64
        and not getattr(torch.compiler, "is_compiling", lambda: False)()
        and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
    ):
        from ._triton_hybrid import _should_use_triton, triton_butterfly_orthogonal_apply

        if _should_use_triton(x):
            return triton_butterfly_orthogonal_apply(
                x, stage_angles, block_size=block_size, inverse=inverse
            )

    active_dim = n_blocks * block_size
    prefix_shape = x.shape[:-1]
    n_rows = int(math.prod(prefix_shape)) if prefix_shape else 1
    tail = x[..., active_dim:] if active_dim < dim else None

    if (
        block_size <= _BUTTERFLY_BLOCK_MATRIX_MAX_SIZE
        and len(stage_angles) >= 2
        and n_rows >= 2 * block_size
    ):
        block_mats = _build_butterfly_block_matrices(
            stage_angles,
            block_size,
            device=x.device,
            dtype=x.dtype,
            inverse=inverse,
        )
        head_3d = x[..., :active_dim].reshape(n_rows, n_blocks, block_size)
        rot = (
            torch.bmm(head_3d.transpose(0, 1), block_mats)
            .transpose(0, 1)
            .reshape(*prefix_shape, active_dim)
        )
        if tail is not None:
            return torch.cat((rot, tail), dim=-1)
        return rot

    head = x[..., :active_dim].reshape(*prefix_shape, n_blocks, block_size)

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


def _build_mpo_linear_cls() -> type:
    torch, nn, _ = _import_torch()

    class _MPOLinear(nn.Module):
        """Native PyTorch Matrix Product Operator (MPO) linear layer.

        Supports arbitrary ``(in_features, out_features)``, arbitrary leading batch/sequence
        dimensions, ``bfloat16``/``float16`` AMP, ``torch.compile``, and exact TT-SVD
        compression from pretrained ``nn.Linear`` layers via ``from_linear``.
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            bond_dim: int = 8,
            n_modes: int | None = None,
            bias: bool = True,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            self.in_features = _validate_positive_int(in_features, "in_features")
            self.out_features = _validate_positive_int(out_features, "out_features")
            self.bond_dim = _validate_positive_int(bond_dim, "bond_dim")
            modes = _auto_mode_count(self.in_features, self.out_features, n_modes)
            self.in_dims = factorize_dimension(self.in_features, modes)
            self.out_dims = factorize_dimension(self.out_features, modes)
            self.n_modes = modes
            self.bond_dims = _mpo_bond_schedule(self.out_dims, self.in_dims, self.bond_dim)
            self._in_padded = int(math.prod(self.in_dims))
            self._out_padded = int(math.prod(self.out_dims))
            self._interleaved_shape = tuple(
                d for pair in zip(self.out_dims, self.in_dims, strict=True) for d in pair
            )
            self._materialize_perm = tuple(range(0, 2 * modes, 2)) + tuple(
                range(1, 2 * modes, 2)
            )

            target_std = (1.0 / math.sqrt(float(self.in_features))) ** (1.0 / float(modes))
            cores = []
            for k in range(modes):
                r_l, r_r = self.bond_dims[k], self.bond_dims[k + 1]
                fan_scale = 1.0 / math.sqrt(float(max(1, r_l * self.in_dims[k])))
                std = min(target_std, fan_scale)
                t = torch.empty(
                    (r_l, self.out_dims[k], self.in_dims[k], r_r),
                    device=device,
                    dtype=dtype,
                )
                nn.init.normal_(t, mean=0.0, std=std)
                cores.append(nn.Parameter(t))
            self.cores = nn.ParameterList(cores)
            if bias:
                self.bias = nn.Parameter(
                    torch.zeros(self.out_features, device=device, dtype=dtype)
                )
            else:
                self.register_parameter("bias", None)
            self.relative_frobenius_error: float | None = None

        @property
        def mpo_parameters(self) -> int:
            return int(sum(p.numel() for p in self.cores))

        @property
        def dense_parameters(self) -> int:
            return int(self.in_features * self.out_features)

        @property
        def compression_ratio(self) -> float:
            return float(self.dense_parameters) / float(max(1, self.mpo_parameters))

        def dense_weight(self) -> Any:
            return _materialize_mpo_weight(
                self.cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                interleaved_shape=self._interleaved_shape,
                perm=self._materialize_perm,
            )

        def forward(self, x: Any) -> Any:
            y = _contract_mpo_forward(
                x,
                self.cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                in_padded=self._in_padded,
                out_padded=self._out_padded,
                interleaved_shape=self._interleaved_shape,
                perm=self._materialize_perm,
            )
            if self.bias is not None:
                bias = (
                    self.bias
                    if self.bias.device == y.device and self.bias.dtype == y.dtype
                    else self.bias.to(device=y.device, dtype=y.dtype)
                )
                y = y + bias
            return y

        @classmethod
        def from_linear(
            cls,
            linear: Any,
            *,
            bond_dim: int = 8,
            n_modes: int | None = None,
        ) -> Any:
            """Compress a pretrained ``torch.nn.Linear`` into an ``MPOLinear`` via TT-SVD."""
            if not isinstance(linear, nn.Linear):
                raise ValidationError(f"Expected torch.nn.Linear; got {type(linear).__name__}.")
            w_np = linear.weight.detach().to(device="cpu", dtype=torch.float64).numpy()
            layer = cls(
                linear.in_features,
                linear.out_features,
                bond_dim=bond_dim,
                n_modes=n_modes,
                bias=linear.bias is not None,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
            np_cores = _tt_svd_decompose(w_np, layer.out_dims, layer.in_dims, layer.bond_dim)
            with torch.no_grad():
                layer.cores = nn.ParameterList(
                    [
                        nn.Parameter(
                            torch.as_tensor(
                                c, device=linear.weight.device, dtype=linear.weight.dtype
                            ).clone()
                        )
                        for c in np_cores
                    ]
                )
                layer.bond_dims = tuple(int(c.shape[0]) for c in layer.cores) + (
                    int(layer.cores[-1].shape[3]),
                )
                if linear.bias is not None and layer.bias is not None:
                    layer.bias.copy_(linear.bias.detach())
                recon = layer.dense_weight().detach().to(device="cpu", dtype=torch.float64).numpy()
                w_norm = float(np.linalg.norm(w_np))
                err = float(np.linalg.norm(w_np - recon))
                layer.relative_frobenius_error = err / w_norm if w_norm > 0.0 else 0.0
            return layer

        def to_linear(self) -> Any:
            """Reconstruct a standard ``torch.nn.Linear`` with zero inference overhead."""
            w = self.dense_weight().detach()
            linear = nn.Linear(
                self.in_features,
                self.out_features,
                bias=self.bias is not None,
                device=w.device,
                dtype=w.dtype,
            )
            with torch.no_grad():
                linear.weight.copy_(w)
                if self.bias is not None and linear.bias is not None:
                    linear.bias.copy_(self.bias.detach())
            return linear

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bond_dim={self.bond_dim}, in_dims={self.in_dims}, out_dims={self.out_dims}, "
                f"compression={self.compression_ratio:.2f}x"
            )

    _MPOLinear.__name__ = "MPOLinear"
    _MPOLinear.__qualname__ = "MPOLinear"
    return _MPOLinear


def _build_mpo_lora_linear_cls() -> type:
    torch, nn, _ = _import_torch()

    class _MPOLoRALinear(nn.Module):
        """Tensor-network MPO-LoRA adapter wrapping a pretrained ``torch.nn.Linear``.

        Computes ``y = base_layer(x) + (alpha / bond_dim) * MPO(dropout(x))`` with exact
        zero-initialization at step 0 and exact in-place ``merge()`` / ``unmerge()``.
        """

        def __init__(
            self,
            base_layer: Any,
            *,
            bond_dim: int = 4,
            n_modes: int | None = None,
            alpha: float = 1.0,
            dropout: float = 0.0,
            freeze_base: bool = True,
        ) -> None:
            super().__init__()
            if not isinstance(base_layer, nn.Linear):
                raise ValidationError(
                    f"MPOLoRALinear requires a torch.nn.Linear base_layer; got {type(base_layer).__name__}."
                )
            self.bond_dim = _validate_positive_int(bond_dim, "bond_dim")
            self.alpha = _validate_finite_float(alpha, "alpha")
            if self.alpha <= 0.0:
                raise ValidationError(f"alpha must be strictly positive; got {self.alpha}.")
            drop_p = _validate_finite_float(dropout, "dropout")
            if not (0.0 <= drop_p < 1.0):
                raise ValidationError(f"dropout must be in [0, 1); got {drop_p}.")

            self.base_layer = base_layer
            if freeze_base:
                for p in self.base_layer.parameters():
                    p.requires_grad_(False)

            self.in_features = int(base_layer.in_features)
            self.out_features = int(base_layer.out_features)
            modes = _auto_mode_count(self.in_features, self.out_features, n_modes)
            self.in_dims = factorize_dimension(self.in_features, modes)
            self.out_dims = factorize_dimension(self.out_features, modes)
            self.n_modes = modes
            self.bond_dims = _mpo_bond_schedule(self.out_dims, self.in_dims, self.bond_dim)
            self._in_padded = int(math.prod(self.in_dims))
            self._out_padded = int(math.prod(self.out_dims))
            self._interleaved_shape = tuple(
                d for pair in zip(self.out_dims, self.in_dims, strict=True) for d in pair
            )
            self._materialize_perm = tuple(range(0, 2 * modes, 2)) + tuple(
                range(1, 2 * modes, 2)
            )
            self.scaling = float(self.alpha) / float(self.bond_dim)
            self._has_dropout = drop_p > 0.0
            self.dropout = nn.Dropout(p=drop_p) if self._has_dropout else nn.Identity()
            self.merged = False
            self._merged_delta: Any = None

            device = base_layer.weight.device
            dtype = base_layer.weight.dtype
            cores = []
            for k in range(modes):
                r_l, r_r = self.bond_dims[k], self.bond_dims[k + 1]
                t = torch.empty(
                    (r_l, self.out_dims[k], self.in_dims[k], r_r),
                    device=device,
                    dtype=dtype,
                )
                if k == modes - 1:
                    nn.init.zeros_(t)
                else:
                    std = 1.0 / math.sqrt(float(max(1, r_l * self.in_dims[k])))
                    nn.init.normal_(t, mean=0.0, std=std)
                cores.append(nn.Parameter(t))
            self.mpo_cores = nn.ParameterList(cores)
            self._scale_core_idx = _select_smallest_core_index(self.mpo_cores)

        @property
        def adapter_parameters(self) -> int:
            return int(sum(p.numel() for p in self.mpo_cores))

        def delta_weight(self) -> Any:
            return _materialize_mpo_weight(
                self.mpo_cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                dtype=self.base_layer.weight.dtype,
                device=self.base_layer.weight.device,
                scale=self.scaling,
                scale_core_idx=self._scale_core_idx,
                interleaved_shape=self._interleaved_shape,
                perm=self._materialize_perm,
            )

        def merge(self) -> None:
            """Fold the MPO-LoRA weight update into ``base_layer.weight`` in-place."""
            if self.merged:
                return
            with torch.no_grad():
                delta = self.delta_weight().detach().clone()
                self.base_layer.weight.add_(delta)
            self._merged_delta = delta
            self.merged = True

        def unmerge(self) -> None:
            """Remove the folded MPO-LoRA update from ``base_layer.weight`` in-place."""
            if not self.merged:
                return
            with torch.no_grad():
                delta = self._merged_delta
                if delta is None:
                    delta = self.delta_weight()
                else:
                    delta = delta.to(
                        device=self.base_layer.weight.device,
                        dtype=self.base_layer.weight.dtype,
                    )
                self.base_layer.weight.sub_(delta)
            self._merged_delta = None
            self.merged = False

        def forward(self, x: Any) -> Any:
            base_out = self.base_layer(x)
            if self.merged:
                return base_out
            x_in = self.dropout(x) if self._has_dropout else x
            delta = _contract_mpo_forward(
                x_in,
                self.mpo_cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                scale=self.scaling,
                in_padded=self._in_padded,
                out_padded=self._out_padded,
                scale_core_idx=self._scale_core_idx,
                interleaved_shape=self._interleaved_shape,
                perm=self._materialize_perm,
            )
            if delta.dtype != base_out.dtype:
                delta = delta.to(dtype=base_out.dtype)
            return base_out + delta

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bond_dim={self.bond_dim}, alpha={self.alpha}, merged={self.merged}, "
                f"adapter_params={self.adapter_parameters}"
            )

    _MPOLoRALinear.__name__ = "MPOLoRALinear"
    _MPOLoRALinear.__qualname__ = "MPOLoRALinear"
    return _MPOLoRALinear


def _build_butterfly_oft_linear_cls() -> type:
    torch, nn, _ = _import_torch()

    class _ButterflyOFTLinear(nn.Module):
        """Quantum-circuit Butterfly Orthogonal Fine-Tuning (BOFT) adapter for ``nn.Linear``.

        Applies an exact special-orthogonal Givens-rotation butterfly operator
        ``R(theta) in SO(out_features)`` to the pretrained output representation:
        ``y = R(theta) (W_0 x) + b_0``. Strictly preserves singular values and
        hyperspherical energy of ``W_0``, initializes to exact identity ``R(0) = I``,
        runs in ``O(out_features * log(block_size))`` without dense matrix allocation,
        and supports exact in-place ``merge()`` / ``unmerge()``.
        """

        def __init__(
            self,
            base_layer: Any,
            *,
            block_size: int = 16,
            depth: int | None = None,
            freeze_base: bool = True,
        ) -> None:
            super().__init__()
            if not isinstance(base_layer, nn.Linear):
                raise ValidationError(
                    f"ButterflyOFTLinear requires a torch.nn.Linear base_layer; got {type(base_layer).__name__}."
                )
            req_block = _validate_positive_int(block_size, "block_size", minimum=2)
            if req_block & (req_block - 1) != 0:
                raise ValidationError(
                    f"block_size must be a power of 2 >= 2; got {req_block}."
                )

            self.base_layer = base_layer
            if freeze_base:
                for p in self.base_layer.parameters():
                    p.requires_grad_(False)

            self.in_features = int(base_layer.in_features)
            self.out_features = int(base_layer.out_features)
            if self.out_features < 2:
                self.block_size = 1
                max_depth = 0
            else:
                eff_block = req_block
                while eff_block > self.out_features and eff_block > 2:
                    eff_block //= 2
                self.block_size = eff_block
                max_depth = int(round(math.log2(self.block_size)))

            if depth is None:
                eff_depth = max_depth
            else:
                eff_depth = _validate_positive_int(depth, "depth", minimum=1)
                if max_depth > 0:
                    eff_depth = min(eff_depth, max_depth)
                else:
                    eff_depth = 0
            self.depth = eff_depth
            self.num_blocks = (
                self.out_features // self.block_size if self.block_size >= 2 else 0
            )
            self.merged = False
            self._merged_angles: tuple[Any, ...] | None = None

            device = base_layer.weight.device
            dtype = base_layer.weight.dtype
            stages = []
            for stage_idx in range(self.depth):
                stride = 1 << stage_idx
                groups = self.block_size // (2 * stride)
                stages.append(
                    nn.Parameter(
                        torch.zeros(
                            (self.num_blocks, groups, stride),
                            device=device,
                            dtype=dtype,
                        )
                    )
                )
            self.stage_angles = nn.ParameterList(stages)

        @property
        def adapter_parameters(self) -> int:
            return int(sum(p.numel() for p in self.stage_angles))

        def orthogonal_matrix(self) -> Any:
            """Materialize the exact ``(out_features, out_features)`` orthogonal matrix ``R``."""
            device = self.base_layer.weight.device
            dtype = self.base_layer.weight.dtype
            if (
                self.num_blocks > 0
                and self.depth > 0
                and self.block_size <= _BUTTERFLY_BLOCK_MATRIX_MAX_SIZE
            ):
                blocks = _build_butterfly_block_matrices(
                    self.stage_angles,
                    self.block_size,
                    device=device,
                    dtype=dtype,
                    inverse=False,
                ).transpose(-1, -2)
                active_dim = self.num_blocks * self.block_size
                mat = torch.zeros((self.out_features, self.out_features), device=device, dtype=dtype)
                idx = torch.arange(self.num_blocks, device=device)
                mat_blocks = mat[:active_dim, :active_dim].view(
                    self.num_blocks, self.block_size, self.num_blocks, self.block_size
                )
                mat_blocks[idx, :, idx, :] = blocks
                if active_dim < self.out_features:
                    tail_idx = torch.arange(active_dim, self.out_features, device=device)
                    mat[tail_idx, tail_idx] = 1
                return mat.contiguous()
            eye = torch.eye(self.out_features, device=device, dtype=dtype)
            # Apply R to rows of I_d (= columns of R^T), then transpose to obtain R
            return _apply_butterfly_orthogonal(
                eye, self.stage_angles, self.block_size, inverse=False
            ).T.contiguous()

        def merge(self) -> None:
            """Fold ``R(theta)`` into ``base_layer.weight`` in-place in ``O(d_out * d_in * log B)``."""
            if self.merged:
                return
            with torch.no_grad():
                angles = tuple(p.detach().clone() for p in self.stage_angles)
                w_t = self.base_layer.weight.T
                rot_t = _apply_butterfly_orthogonal(
                    w_t, angles, self.block_size, inverse=False
                )
                self.base_layer.weight.copy_(rot_t.T)
            self._merged_angles = angles
            self.merged = True

        def unmerge(self) -> None:
            """Apply ``R(theta)^T`` to restore original ``base_layer.weight`` in-place."""
            if not self.merged:
                return
            with torch.no_grad():
                angles = self._merged_angles if self._merged_angles is not None else self.stage_angles
                w_t = self.base_layer.weight.T
                unrot_t = _apply_butterfly_orthogonal(
                    w_t, angles, self.block_size, inverse=True
                )
                self.base_layer.weight.copy_(unrot_t.T)
            self._merged_angles = None
            self.merged = False

        def forward(self, x: Any) -> Any:
            if self.merged or self.depth == 0:
                return self.base_layer(x)
            # Apply W_0 x without bias, rotate by R(theta), then add bias so R acts strictly on W_0
            w = self.base_layer.weight
            linear_out = torch.nn.functional.linear(x, w, bias=None)
            rotated = _apply_butterfly_orthogonal(
                linear_out, self.stage_angles, self.block_size, inverse=False
            )
            if self.base_layer.bias is not None:
                rotated = rotated + self.base_layer.bias.to(
                    device=rotated.device, dtype=rotated.dtype
                )
            return rotated

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"block_size={self.block_size}, depth={self.depth}, merged={self.merged}, "
                f"adapter_params={self.adapter_parameters}"
            )

    _ButterflyOFTLinear.__name__ = "ButterflyOFTLinear"
    _ButterflyOFTLinear.__qualname__ = "ButterflyOFTLinear"
    return _ButterflyOFTLinear


_MPO_LINEAR_CLS: type | None = None
_MPO_LORA_CLS: type | None = None
_BUTTERFLY_OFT_CLS: type | None = None


def MPOLinear(*args: Any, **kwargs: Any) -> Any:
    """Instantiate a native PyTorch Matrix Product Operator (MPO) linear layer."""
    global _MPO_LINEAR_CLS
    if _MPO_LINEAR_CLS is None:
        _MPO_LINEAR_CLS = _build_mpo_linear_cls()
    return _MPO_LINEAR_CLS(*args, **kwargs)


def _mpo_linear_from_linear(linear: Any, *, bond_dim: int = 8, n_modes: int | None = None) -> Any:
    global _MPO_LINEAR_CLS
    if _MPO_LINEAR_CLS is None:
        _MPO_LINEAR_CLS = _build_mpo_linear_cls()
    return _MPO_LINEAR_CLS.from_linear(linear, bond_dim=bond_dim, n_modes=n_modes)


MPOLinear.from_linear = _mpo_linear_from_linear  # type: ignore[attr-defined]


def MPOLoRALinear(*args: Any, **kwargs: Any) -> Any:
    """Instantiate a tensor-network MPO-LoRA adapter wrapping a pretrained ``nn.Linear``."""
    global _MPO_LORA_CLS
    if _MPO_LORA_CLS is None:
        _MPO_LORA_CLS = _build_mpo_lora_linear_cls()
    return _MPO_LORA_CLS(*args, **kwargs)


def ButterflyOFTLinear(*args: Any, **kwargs: Any) -> Any:
    """Instantiate a quantum-circuit Butterfly Orthogonal Fine-Tuning adapter."""
    global _BUTTERFLY_OFT_CLS
    if _BUTTERFLY_OFT_CLS is None:
        _BUTTERFLY_OFT_CLS = _build_butterfly_oft_linear_cls()
    return _BUTTERFLY_OFT_CLS(*args, **kwargs)


def _is_adapter_module(mod: Any) -> bool:
    cls_name = type(mod).__name__
    return cls_name in {"MPOLoRALinear", "ButterflyOFTLinear"} and hasattr(mod, "base_layer")


@dataclass(frozen=True)
class QuantumAdapterConfig:
    """Configuration for injecting quantum-inspired adapters into PyTorch / HuggingFace models."""

    method: AdapterMethod = "mpo_lora"
    target_modules: tuple[str, ...] | None = None
    bond_dim: int = 4
    n_modes: int | None = None
    alpha: float = 1.0
    dropout: float = 0.0
    butterfly_block_size: int = 16
    butterfly_depth: int | None = None
    freeze_base: bool = True

    def __post_init__(self) -> None:
        if self.method not in ("mpo_lora", "butterfly_oft"):
            raise ValidationError(
                f"method must be 'mpo_lora' or 'butterfly_oft'; got {self.method!r}."
            )
        if self.target_modules is not None:
            if isinstance(self.target_modules, (str, bytes)) or not all(
                isinstance(t, str) and t for t in self.target_modules
            ):
                raise ValidationError(
                    "target_modules must be None or a sequence of non-empty strings."
                )
        _validate_positive_int(self.bond_dim, "bond_dim")
        if self.n_modes is not None:
            _validate_positive_int(self.n_modes, "n_modes")
        alpha_f = _validate_finite_float(self.alpha, "alpha")
        if alpha_f <= 0.0:
            raise ValidationError(f"alpha must be strictly positive; got {alpha_f}.")
        drop_f = _validate_finite_float(self.dropout, "dropout")
        if not (0.0 <= drop_f < 1.0):
            raise ValidationError(f"dropout must be in [0, 1); got {drop_f}.")
        blk = _validate_positive_int(self.butterfly_block_size, "butterfly_block_size", minimum=2)
        if blk & (blk - 1) != 0:
            raise ValidationError(
                f"butterfly_block_size must be a power of 2 >= 2; got {blk}."
            )
        if self.butterfly_depth is not None:
            _validate_positive_int(self.butterfly_depth, "butterfly_depth", minimum=1)


@dataclass(frozen=True)
class AdapterInjectionReport:
    """Summary returned by ``inject_quantum_adapters``."""

    method: str
    replaced_modules: tuple[str, ...]
    trainable_parameters: int
    total_parameters: int
    trainable_ratio: float


@dataclass(frozen=True)
class AdapterSummary:
    """Diagnostic breakdown of parameters and injected adapters in a PyTorch model."""

    total_parameters: int
    trainable_parameters: int
    adapter_parameters: int
    trainable_ratio: float
    adapter_modules: tuple[str, ...]
    merged_modules: tuple[str, ...]


@dataclass(frozen=True)
class CompressionReport:
    """Summary returned by ``compress_linear_layers``."""

    compressed_modules: tuple[str, ...]
    original_parameters: int
    compressed_parameters: int
    compression_ratio: float
    mean_relative_frobenius_error: float
    max_relative_frobenius_error: float


def _matches_target(full_name: str, target_modules: Sequence[str] | None) -> bool:
    if target_modules is None:
        return True
    leaf = full_name.rsplit(".", 1)[-1]
    for pattern in target_modules:
        if full_name == pattern or leaf == pattern or full_name.endswith(f".{pattern}"):
            return True
        if any(ch in pattern for ch in "*?[]^$()+|"):
            try:
                if re.search(pattern, full_name) is not None:
                    return True
            except re.error as exc:
                raise ValidationError(
                    f"Invalid regex pattern in target_modules: {pattern!r} ({exc})."
                ) from exc
    return False


def _set_submodule(root: Any, dotted_name: str, new_module: Any) -> None:
    if "." in dotted_name:
        parent_name, attr = dotted_name.rsplit(".", 1)
        parent = root.get_submodule(parent_name)
    else:
        parent = root
        attr = dotted_name
    setattr(parent, attr, new_module)


def inject_quantum_adapters(
    model: Any,
    config: QuantumAdapterConfig | None = None,
    **kwargs: Any,
) -> AdapterInjectionReport:
    """Inject MPO-LoRA or Butterfly-OFT adapters into matching ``nn.Linear`` layers in-place.

    Compatible with PyTorch ``nn.Module``, HuggingFace ``transformers``, ``timm``, and
    ``diffusers`` models without requiring those packages at import time.
    """
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")
    if config is not None and kwargs:
        raise ValidationError("Pass either config or keyword arguments, not both.")
    cfg = config if config is not None else QuantumAdapterConfig(**kwargs)

    if cfg.freeze_base:
        existing_adapter_param_ids: set[int] = set()
        for mod in model.modules():
            if _is_adapter_module(mod):
                for p_name, p in mod.named_parameters():
                    if not p_name.startswith("base_layer."):
                        existing_adapter_param_ids.add(id(p))
        for p in model.parameters():
            if id(p) not in existing_adapter_param_ids:
                p.requires_grad_(False)

    targets: list[tuple[str, Any]] = []
    for name, mod in list(model.named_modules()):
        if not name:
            continue
        if isinstance(mod, nn.Linear) and _matches_target(name, cfg.target_modules):
            # Skip base_layer already inside an injected adapter
            if "." in name:
                parent_name = name.rsplit(".", 1)[0]
                if _is_adapter_module(model.get_submodule(parent_name)):
                    continue
            targets.append((name, mod))

    replaced: list[str] = []
    for name, linear in targets:
        if cfg.method == "mpo_lora":
            wrapped = MPOLoRALinear(
                linear,
                bond_dim=cfg.bond_dim,
                n_modes=cfg.n_modes,
                alpha=cfg.alpha,
                dropout=cfg.dropout,
                freeze_base=cfg.freeze_base,
            )
        else:
            wrapped = ButterflyOFTLinear(
                linear,
                block_size=cfg.butterfly_block_size,
                depth=cfg.butterfly_depth,
                freeze_base=cfg.freeze_base,
            )
        _set_submodule(model, name, wrapped)
        replaced.append(name)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return AdapterInjectionReport(
        method=cfg.method,
        replaced_modules=tuple(replaced),
        trainable_parameters=int(trainable_params),
        total_parameters=int(total_params),
        trainable_ratio=float(trainable_params) / float(max(1, total_params)),
    )


def merge_quantum_adapters(model: Any, *, unwrap: bool = False) -> int:
    """Merge all injected quantum adapters into their base ``nn.Linear`` layers.

    When ``unwrap=True``, replaces each adapter wrapper with its merged vanilla
    ``nn.Linear`` for zero-dependency inference, ONNX export, or vLLM/TensorRT deployment.
    """
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    adapters = [(name, mod) for name, mod in list(model.named_modules()) if _is_adapter_module(mod)]
    count = 0
    for name, mod in adapters:
        mod.merge()
        if unwrap and name:
            _set_submodule(model, name, mod.base_layer)
        count += 1
    return count


def unmerge_quantum_adapters(model: Any) -> int:
    """Reverse in-place merging on all injected quantum adapters."""
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    count = 0
    for _, mod in model.named_modules():
        if _is_adapter_module(mod):
            mod.unmerge()
            count += 1
    return count


def extract_adapter_state_dict(model: Any) -> dict[str, Any]:
    """Extract only quantum adapter parameters into a lightweight PEFT-style state dict."""
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    adapter_prefixes = tuple(
        ("" if not name else f"{name}.")
        for name, mod in model.named_modules()
        if _is_adapter_module(mod)
    )
    out: dict[str, Any] = {}
    for key, tensor in model.state_dict().items():
        for prefix in adapter_prefixes:
            if key.startswith(prefix) and not key[len(prefix) :].startswith("base_layer."):
                out[key] = tensor.detach().clone()
                break
    return out


def load_adapter_state_dict(
    model: Any,
    state_dict: dict[str, Any],
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load an adapter-only state dict back into a model with injected quantum adapters."""
    torch, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    expected = extract_adapter_state_dict(model)
    expected_keys = set(expected.keys())
    provided_keys = set(state_dict.keys())
    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)
    if strict and (missing or unexpected):
        raise ValidationError(
            f"Adapter state_dict mismatch: missing={missing}, unexpected={unexpected}."
        )
    params_by_name = dict(model.named_parameters())
    keys_to_load = sorted(expected_keys & provided_keys)
    for key in keys_to_load:
        target = params_by_name[key]
        src = state_dict[key]
        if tuple(target.shape) != tuple(src.shape):
            raise ValidationError(
                f"Shape mismatch for adapter tensor {key!r}: expected {tuple(target.shape)}, got {tuple(src.shape)}."
            )

    merged_adapters = [
        mod for mod in model.modules() if _is_adapter_module(mod) and getattr(mod, "merged", False)
    ]
    for mod in merged_adapters:
        mod.unmerge()
    try:
        with torch.no_grad():
            for key in keys_to_load:
                target = params_by_name[key]
                src = state_dict[key]
                target.copy_(src.to(device=target.device, dtype=target.dtype))
    finally:
        for mod in merged_adapters:
            mod.merge()
    return missing, unexpected


def save_quantum_adapter(
    model: Any,
    directory: str | Path,
    config: QuantumAdapterConfig | None = None,
) -> Path:
    """Save adapter weights and ``adapter_config.json`` in a PEFT-compatible directory layout."""
    torch, _, _ = _import_torch()
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = extract_adapter_state_dict(model)

    meta: dict[str, Any] = {
        "format": "openqml_quantum_adapter_v1",
        "num_tensors": len(state),
    }
    if config is not None:
        cfg_dict = asdict(config)
        if cfg_dict["target_modules"] is not None:
            cfg_dict["target_modules"] = list(cfg_dict["target_modules"])
        meta["config"] = cfg_dict

    try:
        from safetensors.torch import save_file as _st_save

        weights_file = out_dir / "adapter_model.safetensors"
        _st_save(state, str(weights_file))
        meta["weights_file"] = weights_file.name
    except ImportError:
        weights_file = out_dir / "adapter_model.pt"
        torch.save(state, weights_file)
        meta["weights_file"] = weights_file.name

    (out_dir / "adapter_config.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return out_dir


def load_quantum_adapter(
    model: Any,
    directory: str | Path,
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load saved quantum adapter weights (and auto-inject from config if not yet injected)."""
    torch, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")
    in_dir = Path(directory)
    cfg_path = in_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise ValidationError(f"Missing adapter_config.json in {in_dir}.")
    try:
        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed adapter_config.json in {in_dir}: {exc}.") from exc
    if not isinstance(meta, dict):
        raise ValidationError(
            f"adapter_config.json in {in_dir} must contain a JSON object; got {type(meta).__name__}."
        )

    weights_name = meta.get("weights_file", "adapter_model.pt")
    if not isinstance(weights_name, str) or not weights_name:
        raise ValidationError(f"Invalid weights_file entry in {cfg_path}: {weights_name!r}.")
    weights_path = in_dir / weights_name
    if not weights_path.is_file():
        raise ValidationError(f"Missing adapter weights file: {weights_path}.")

    # If model has no injected adapters yet and config was recorded, inject automatically
    has_adapters = any(_is_adapter_module(m) for m in model.modules())
    if not has_adapters and "config" in meta:
        cfg_obj = meta["config"]
        if not isinstance(cfg_obj, dict):
            raise ValidationError("adapter_config.json 'config' field must be a JSON object.")
        cfg_raw = dict(cfg_obj)
        if cfg_raw.get("target_modules") is not None:
            cfg_raw["target_modules"] = tuple(cfg_raw["target_modules"])
        try:
            adapter_cfg = QuantumAdapterConfig(**cfg_raw)
        except TypeError as exc:
            raise ValidationError(f"Invalid adapter config fields in {cfg_path}: {exc}.") from exc
        inject_quantum_adapters(model, adapter_cfg)

    if weights_name.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file as _st_load
        except ImportError as exc:
            raise MissingDependencyError(
                "safetensors is required to load .safetensors adapter checkpoints."
            ) from exc
        state = _st_load(str(weights_path))
    else:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    return load_adapter_state_dict(model, state, strict=strict)


def adapter_summary(model: Any) -> AdapterSummary:
    """Return a concise parameter and merge-state summary for a PyTorch model."""
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter_mods: list[str] = []
    merged_mods: list[str] = []
    adapter_params = 0
    for name, mod in model.named_modules():
        if _is_adapter_module(mod):
            adapter_mods.append(name)
            adapter_params += int(mod.adapter_parameters)
            if mod.merged:
                merged_mods.append(name)
    return AdapterSummary(
        total_parameters=int(total),
        trainable_parameters=int(trainable),
        adapter_parameters=int(adapter_params),
        trainable_ratio=float(trainable) / float(max(1, total)),
        adapter_modules=tuple(adapter_mods),
        merged_modules=tuple(merged_mods),
    )


def compress_linear_layers(
    model: Any,
    *,
    target_modules: Sequence[str] | None = None,
    bond_dim: int = 8,
    n_modes: int | None = None,
) -> CompressionReport:
    """Compress matching ``nn.Linear`` layers in-place into ``MPOLinear`` via exact TT-SVD."""
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")
    b_dim = _validate_positive_int(bond_dim, "bond_dim")

    targets: list[tuple[str, Any]] = []
    for name, mod in list(model.named_modules()):
        if not name or not isinstance(mod, nn.Linear) or not _matches_target(name, target_modules):
            continue
        if "." in name:
            parent_name = name.rsplit(".", 1)[0]
            if _is_adapter_module(model.get_submodule(parent_name)):
                continue
        targets.append((name, mod))
    orig_params = 0
    comp_params = 0
    errors: list[float] = []
    compressed: list[str] = []
    for name, linear in targets:
        mpo = MPOLinear.from_linear(linear, bond_dim=b_dim, n_modes=n_modes)
        _set_submodule(model, name, mpo)
        orig_params += int(linear.in_features * linear.out_features)
        comp_params += int(mpo.mpo_parameters)
        errors.append(float(mpo.relative_frobenius_error or 0.0))
        compressed.append(name)

    return CompressionReport(
        compressed_modules=tuple(compressed),
        original_parameters=int(orig_params),
        compressed_parameters=int(comp_params),
        compression_ratio=float(orig_params) / float(max(1, comp_params)) if orig_params else 1.0,
        mean_relative_frobenius_error=float(np.mean(errors)) if errors else 0.0,
        max_relative_frobenius_error=float(np.max(errors)) if errors else 0.0,
    )


__all__ = [
    "AdapterInjectionReport",
    "AdapterSummary",
    "ButterflyOFTLinear",
    "CompressionReport",
    "MPOLinear",
    "MPOLoRALinear",
    "QuantumAdapterConfig",
    "adapter_summary",
    "compress_linear_layers",
    "extract_adapter_state_dict",
    "factorize_dimension",
    "inject_quantum_adapters",
    "load_adapter_state_dict",
    "load_quantum_adapter",
    "merge_quantum_adapters",
    "save_quantum_adapter",
    "unmerge_quantum_adapters",
]
