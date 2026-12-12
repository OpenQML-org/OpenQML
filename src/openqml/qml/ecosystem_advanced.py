"""Advanced quantum-classical hybrid AI modules for OpenQML.

Provides memory-compressed quantized tensor-network adapters, shared-base sparse
Butterfly Mixture-of-Experts layers, and spectral/entanglement diagnostics for
PyTorch models containing OpenQML hybrid modules:

- ``quantize_nf4_blockwise`` / ``dequantize_nf4_blockwise``: Blockwise 4-bit
  NormalFloat (NF4) quantization using the exact 16-level quantile codebook with
  nibble-packed ``torch.uint8`` storage (2 weights per byte).
- ``MPOQuantizedLoRALinear``: Frozen 4-bit (NF4 or symmetric INT4) base linear
  weights paired with a zero-initialized Matrix Product Operator (MPO-LoRA)
  adapter, supporting on-the-fly dequantization, ``bfloat16`` AMP, and standalone
  ``dequantize_merge()``.
- ``QuantumButterflyMoE``: Sparse top-k Mixture-of-Experts layer where each expert
  applies an ``O(d log B)`` special-orthogonal Butterfly Givens rotation
  ``R_e(theta_e) in SO(d)`` around a shared SwiGLU base FFN with Switch-Transformer
  load-balancing auxiliary loss.
- ``QuantumSpectralReport`` / ``analyze_hybrid_model``: Model-level diagnostic
  analyzer reporting parameter counts, quantized memory footprints, exact MPO
  bipartition von Neumann entanglement entropy, Butterfly rotation angle norms,
  and SSM spectral radii.

PyTorch is imported lazily via module-level ``__getattr__`` so importing this
module never eagerly loads ``torch``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..errors import MissingDependencyError, ValidationError
from .ecosystem import (
    _MPO_MATERIALIZE_MAX_ELEMENTS,
    _auto_mode_count,
    _contract_mpo_forward,
    _materialize_mpo_weight,
    _mpo_bond_schedule,
    factorize_dimension,
)

QuantType = Literal["nf4", "int4"]

__all__ = [
    "MPOQuantizedLoRALinear",
    "QuantumButterflyMoE",
    "QuantumSpectralReport",
    "analyze_hybrid_model",
    "dequantize_nf4_blockwise",
    "quantize_nf4_blockwise",
]

# Exact 16-level 4-bit NormalFloat (NF4) quantile codebook from QLoRA.
_NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
_NF4_MIDPOINTS: tuple[float, ...] = tuple(
    0.5 * (_NF4_CODEBOOK[i] + _NF4_CODEBOOK[i + 1]) for i in range(15)
)

_CLASS_CACHE: dict[str, type] = {}
_NF4_BYTE_LUT_CACHE: dict[Any, Any] = {}
_INT4_BYTE_LUT_CACHE: dict[Any, Any] = {}
_NF4_BYTE_LUT_I64_CACHE: dict[Any, Any] = {}
_INT4_BYTE_LUT_I64_CACHE: dict[Any, Any] = {}


def _get_nf4_byte_lut(torch: Any, device: Any) -> Any:
    lut = _NF4_BYTE_LUT_CACHE.get(device)
    if lut is None:
        cb = torch.tensor(_NF4_CODEBOOK, dtype=torch.float32)
        b = torch.arange(256, dtype=torch.long)
        lut = torch.stack((cb[(b >> 4) & 0x0F], cb[b & 0x0F]), dim=-1).contiguous()
        if device.type != "cpu":
            lut = lut.to(device=device)
        _NF4_BYTE_LUT_CACHE[device] = lut
    return lut


def _get_int4_byte_lut(torch: Any, device: Any) -> Any:
    lut = _INT4_BYTE_LUT_CACHE.get(device)
    if lut is None:
        cb = (torch.arange(16, dtype=torch.float32) - 7.0) / 7.0
        b = torch.arange(256, dtype=torch.long)
        lut = torch.stack((cb[(b >> 4) & 0x0F], cb[b & 0x0F]), dim=-1).contiguous()
        if device.type != "cpu":
            lut = lut.to(device=device)
        _INT4_BYTE_LUT_CACHE[device] = lut
    return lut


def _get_4bit_byte_lut_i64(torch: Any, device: Any, quant_type: QuantType) -> Any:
    """Return a 1D (256,) int64 view of the (256, 2) float32 byte-pair LUT."""
    cache = _NF4_BYTE_LUT_I64_CACHE if quant_type == "nf4" else _INT4_BYTE_LUT_I64_CACHE
    lut_i64 = cache.get(device)
    if lut_i64 is None:
        lut_f32 = (
            _get_nf4_byte_lut(torch, device)
            if quant_type == "nf4"
            else _get_int4_byte_lut(torch, device)
        )
        lut_i64 = lut_f32.contiguous().view(torch.int64).reshape(256)
        cache[device] = lut_i64
    return lut_i64


def _dequantize_4bit_lut_i64(
    torch: Any,
    F: Any,
    flat_packed: Any,
    absmax: Any,
    shape: tuple[int, ...],
    numel: int,
    bsize: int,
    n_blocks: int,
    out_dtype: Any,
    lut_i64: Any,
) -> Any:
    """Unpack two 4-bit weights per byte via a single 64-bit LUT gather and scale in-place."""
    device = flat_packed.device
    scales = (
        absmax
        if absmax.device == device and absmax.dtype == torch.float32
        else absmax.to(device=device, dtype=torch.float32)
    ).reshape(n_blocks, 1)

    vals = torch.index_select(lut_i64, 0, flat_packed.to(torch.int64)).view(torch.float32)
    padded_numel = n_blocks * bsize
    if padded_numel == numel and int(vals.numel()) == numel:
        vals = vals.reshape(n_blocks, bsize)
        vals.mul_(scales)
        out = vals.reshape(shape)
        return out if out.dtype == out_dtype else out.to(dtype=out_dtype)

    if int(vals.numel()) > numel:
        vals = vals[:numel]
    if padded_numel > numel:
        vals = F.pad(vals, (0, padded_numel - numel))
    vals = vals.reshape(n_blocks, bsize)
    vals.mul_(scales)
    dequant = vals.reshape(-1)
    if padded_numel > numel:
        dequant = dequant[:numel]
    out = dequant.reshape(shape)
    return out if out.dtype == out_dtype else out.to(dtype=out_dtype)


def _import_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for openqml.qml.ecosystem_advanced. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_real(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
    maximum_exclusive: float | None = None,
) -> float:
    if isinstance(value, (bool, complex)) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    if strictly_positive and val <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {val!r}.")
    if minimum is not None and val < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {val!r}.")
    if maximum_exclusive is not None and val >= maximum_exclusive:
        raise ValidationError(f"{name} must be < {maximum_exclusive}; got {val!r}.")
    return val


_AUTOCAST_DEVICE_TYPES = frozenset({"cpu", "cuda", "xpu", "hpu", "mps", "ipu"})


def _target_output_dtype(torch: Any, x: Any) -> Any:
    dev_type = x.device.type
    if dev_type in _AUTOCAST_DEVICE_TYPES and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _pack_nibbles(codes: Any) -> Any:
    """Pack a 1D uint8 tensor of 4-bit codes [0..15] into 2 codes per byte."""
    torch, _, _ = _import_torch()
    flat = codes.reshape(-1).to(dtype=torch.uint8)
    n = int(flat.numel())
    if n == 0:
        return flat
    if n % 2 == 1:
        flat = torch.cat((flat, flat.new_zeros((1,))), dim=0)
    pairs = flat.reshape(-1, 2)
    return ((pairs[:, 0] & 0x0F) << 4) | (pairs[:, 1] & 0x0F)


def _unpack_nibbles(packed_uint8: Any, numel: int) -> Any:
    """Unpack a 1D uint8 nibble-packed tensor into ``numel`` 4-bit codes."""
    torch, _, _ = _import_torch()
    if numel == 0:
        return packed_uint8.new_empty((0,), dtype=torch.uint8)
    expected_bytes = (numel + 1) // 2
    flat = packed_uint8.reshape(-1)
    if int(flat.numel()) != expected_bytes:
        raise ValidationError(
            f"packed_uint8 has {int(flat.numel())} bytes; expected {expected_bytes} "
            f"for {numel} elements."
        )
    high = (flat >> 4) & 0x0F
    low = flat & 0x0F
    return torch.stack((high, low), dim=-1).reshape(-1)[:numel]


def quantize_nf4_blockwise(
    weight: Any,
    block_size: int = 64,
) -> tuple[Any, Any, tuple[int, ...]]:
    """Quantize a tensor into blockwise nibble-packed 4-bit NormalFloat (NF4).

    Args:
        weight: Floating-point ``torch.Tensor`` of arbitrary shape.
        block_size: Number of contiguous elements sharing one ``absmax`` scale.

    Returns:
        Tuple ``(packed_uint8, absmax, orig_shape)`` where ``packed_uint8`` has
        dtype ``torch.uint8`` and length ``ceil(numel / 2)`` (2 weights per byte),
        ``absmax`` has dtype ``torch.float32`` and length ``ceil(numel / block_size)``,
        and ``orig_shape`` records ``tuple(weight.shape)``.
    """
    torch, _, F = _import_torch()
    if not isinstance(weight, torch.Tensor):
        raise ValidationError(f"weight must be a torch.Tensor; got {type(weight).__name__}.")
    if weight.is_complex():
        raise ValidationError(
            f"weight must be a real-valued tensor; got complex dtype {weight.dtype}."
        )
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)

    orig_shape = tuple(int(s) for s in weight.shape)
    numel = int(weight.numel())
    device = weight.device
    if numel == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.uint8),
            torch.empty((0,), device=device, dtype=torch.float32),
            orig_shape,
        )

    flat = weight.detach().reshape(-1).float()
    if not getattr(flat, "is_meta", False) and not bool(torch.isfinite(flat).all().item()):
        raise ValidationError("weight contains NaN or Inf values and cannot be quantized.")
    n_blocks = (numel + bsize - 1) // bsize
    padded_numel = n_blocks * bsize
    if padded_numel > numel:
        flat = F.pad(flat, (0, padded_numel - numel))

    blocks = flat.reshape(n_blocks, bsize)
    absmax = blocks.abs().amax(dim=1)
    safe_absmax = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
    normalized = (blocks / safe_absmax.unsqueeze(1)).clamp(-1.0, 1.0)

    midpoints = torch.tensor(_NF4_MIDPOINTS, device=device, dtype=torch.float32)
    codes = torch.bucketize(normalized.reshape(-1)[:numel], midpoints).to(dtype=torch.uint8)
    packed = _pack_nibbles(codes)
    return packed, absmax, orig_shape


def dequantize_nf4_blockwise(
    packed_uint8: Any,
    absmax: Any,
    orig_shape: Sequence[int],
    block_size: int = 64,
    dtype: Any = None,
) -> Any:
    """Dequantize a blockwise nibble-packed NF4 tensor back to floating point."""
    torch, _, F = _import_torch()
    if not isinstance(packed_uint8, torch.Tensor):
        raise ValidationError(
            f"packed_uint8 must be a torch.Tensor; got {type(packed_uint8).__name__}."
        )
    if packed_uint8.dtype != torch.uint8:
        raise ValidationError(f"packed_uint8 must have dtype torch.uint8; got {packed_uint8.dtype}.")
    if not isinstance(absmax, torch.Tensor):
        raise ValidationError(f"absmax must be a torch.Tensor; got {type(absmax).__name__}.")
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)

    shape = tuple(_validate_positive_int(s, "orig_shape entry", minimum=0) for s in orig_shape)
    numel = int(math.prod(shape)) if shape else 1
    out_dtype = torch.float32 if dtype is None else dtype
    device = packed_uint8.device
    if numel == 0:
        if int(packed_uint8.numel()) != 0 or int(absmax.numel()) != 0:
            raise ValidationError(
                f"Expected empty packed_uint8 and absmax for empty orig_shape {shape}; "
                f"got {int(packed_uint8.numel())} bytes and {int(absmax.numel())} blocks."
            )
        return torch.empty(shape, device=device, dtype=out_dtype)

    n_blocks = (numel + bsize - 1) // bsize
    if int(absmax.numel()) != n_blocks:
        raise ValidationError(
            f"absmax has {int(absmax.numel())} blocks; expected {n_blocks} for shape {shape} "
            f"with block_size={bsize}."
        )

    expected_bytes = (numel + 1) // 2
    flat_packed = packed_uint8.reshape(-1)
    if int(flat_packed.numel()) != expected_bytes:
        raise ValidationError(
            f"packed_uint8 has {int(flat_packed.numel())} bytes; expected {expected_bytes} "
            f"for {numel} elements."
        )

    if getattr(packed_uint8, "is_meta", False):
        return torch.empty(shape, device=device, dtype=out_dtype)

    lut_i64 = _get_4bit_byte_lut_i64(torch, device, "nf4")
    return _dequantize_4bit_lut_i64(
        torch, F, flat_packed, absmax, shape, numel, bsize, n_blocks, out_dtype, lut_i64
    )


def _quantize_int4_blockwise(
    weight: Any,
    block_size: int = 64,
) -> tuple[Any, Any, tuple[int, ...]]:
    """Quantize a tensor into symmetric signed 4-bit integers [-7, 7], nibble-packed."""
    torch, _, F = _import_torch()
    if weight.is_complex():
        raise ValidationError(
            f"weight must be a real-valued tensor; got complex dtype {weight.dtype}."
        )
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)
    orig_shape = tuple(int(s) for s in weight.shape)
    numel = int(weight.numel())
    device = weight.device
    if numel == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.uint8),
            torch.empty((0,), device=device, dtype=torch.float32),
            orig_shape,
        )

    flat = weight.detach().reshape(-1).float()
    if not getattr(flat, "is_meta", False) and not bool(torch.isfinite(flat).all().item()):
        raise ValidationError("weight contains NaN or Inf values and cannot be quantized.")
    n_blocks = (numel + bsize - 1) // bsize
    padded_numel = n_blocks * bsize
    if padded_numel > numel:
        flat = F.pad(flat, (0, padded_numel - numel))

    blocks = flat.reshape(n_blocks, bsize)
    absmax = blocks.abs().amax(dim=1)
    safe_absmax = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
    scaled = (blocks / safe_absmax.unsqueeze(1)).clamp(-1.0, 1.0) * 7.0
    q_signed = torch.round(scaled).clamp(-7.0, 7.0)
    codes = (q_signed + 7.0).reshape(-1)[:numel].to(dtype=torch.uint8)
    return _pack_nibbles(codes), absmax, orig_shape


def _dequantize_int4_blockwise(
    packed_uint8: Any,
    absmax: Any,
    orig_shape: Sequence[int],
    block_size: int = 64,
    dtype: Any = None,
) -> Any:
    """Dequantize a blockwise symmetric INT4 nibble-packed tensor."""
    torch, _, F = _import_torch()
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)
    shape = tuple(_validate_positive_int(s, "orig_shape entry", minimum=0) for s in orig_shape)
    numel = int(math.prod(shape)) if shape else 1
    out_dtype = torch.float32 if dtype is None else dtype
    device = packed_uint8.device
    if numel == 0:
        if int(packed_uint8.numel()) != 0 or int(absmax.numel()) != 0:
            raise ValidationError(
                f"Expected empty packed_uint8 and absmax for empty orig_shape {shape}; "
                f"got {int(packed_uint8.numel())} bytes and {int(absmax.numel())} blocks."
            )
        return torch.empty(shape, device=device, dtype=out_dtype)

    n_blocks = (numel + bsize - 1) // bsize
    if int(absmax.numel()) != n_blocks:
        raise ValidationError(
            f"absmax has {int(absmax.numel())} blocks; expected {n_blocks} for shape {shape} "
            f"with block_size={bsize}."
        )

    expected_bytes = (numel + 1) // 2
    flat_packed = packed_uint8.reshape(-1)
    if int(flat_packed.numel()) != expected_bytes:
        raise ValidationError(
            f"packed_uint8 has {int(flat_packed.numel())} bytes; expected {expected_bytes} "
            f"for {numel} elements."
        )

    if getattr(packed_uint8, "is_meta", False):
        return torch.empty(shape, device=device, dtype=out_dtype)

    lut_i64 = _get_4bit_byte_lut_i64(torch, device, "int4")
    return _dequantize_4bit_lut_i64(
        torch, F, flat_packed, absmax, shape, numel, bsize, n_blocks, out_dtype, lut_i64
    )


def _mpo_bond_entanglement_entropies(cores: Sequence[Any]) -> list[float]:
    """Compute exact von Neumann entanglement entropies across all MPO bipartitions.

    Performs a left-to-right QR sweep followed by a right-to-left SVD sweep on
    the 4-index MPO cores ``(r_k, out_k, in_k, r_{k+1})`` so singular values at
    each internal bond equal the exact operator Schmidt spectrum.
    """
    torch, _, _ = _import_torch()
    n_modes = len(cores)
    if n_modes <= 1 or any(getattr(c, "is_meta", False) for c in cores):
        return []

    with torch.no_grad():
        work = [c.detach().to(device="cpu", dtype=torch.float64) for c in cores]
        # Left-to-right QR canonicalization
        for k in range(n_modes - 1):
            r_l, o_k, i_k, r_r = work[k].shape
            mat = work[k].reshape(r_l * o_k * i_k, r_r)
            q, r_mat = torch.linalg.qr(mat, mode="reduced")
            new_r = int(q.shape[1])
            work[k] = q.reshape(r_l, o_k, i_k, new_r)
            work[k + 1] = torch.tensordot(r_mat, work[k + 1], dims=([1], [0]))

        # Right-to-left SVD to read exact Schmidt values on each internal bond
        entropies: list[float] = []
        for k in range(n_modes - 1, 0, -1):
            r_l, o_k, i_k, r_r = work[k].shape
            mat = work[k].reshape(r_l, o_k * i_k * r_r)
            u, s, _ = torch.linalg.svd(mat, full_matrices=False)
            s_sq = s * s
            total = float(s_sq.sum().item())
            if total <= 0.0 or not math.isfinite(total):
                entropies.append(0.0)
            else:
                probs = s_sq / total
                pos = probs[probs > 0.0]
                entropy = float(-(pos * torch.log(pos)).sum().item())
                entropies.append(max(0.0, entropy))
            us = u * s.unsqueeze(0)
            work[k - 1] = torch.tensordot(work[k - 1], us, dims=([-1], [0]))
        entropies.reverse()
        return entropies


@dataclass(frozen=True)
class QuantumSpectralReport:
    """Diagnostic summary of memory, entanglement, and spectral metrics for a hybrid model."""

    total_parameters: int
    trainable_parameters: int
    quantized_weight_elements: int
    total_memory_bytes: int
    trainable_memory_bytes: int
    quantized_buffer_bytes: int
    mpo_module_count: int
    butterfly_module_count: int
    moe_module_count: int
    ssm_module_count: int
    mean_mpo_entanglement_entropy: float
    max_mpo_entanglement_entropy: float
    butterfly_rms_angle: float
    ssm_max_spectral_radius: float | None


def analyze_hybrid_model(model: Any) -> QuantumSpectralReport:
    """Analyze a PyTorch model containing OpenQML quantum-classical hybrid layers.

    Inspects ``MPOLinear``, ``MPOLoRALinear``, ``ButterflyOFTLinear``,
    ``MPOQuantizedLoRALinear``, ``QuantumButterflyMoE``, and
    ``TorchUnitarySpectralSSM`` submodules to compute parameter counts, actual
    memory footprints (including nibble-packed ``uint8`` buffers), exact MPO
    bipartition entanglement entropies, Butterfly RMS rotation angle, and
    maximum SSM spectral radius.
    """
    _, nn, _ = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    seen_param_ptrs: set[tuple[int, int]] = set()
    total_params = 0
    trainable_params = 0
    trainable_mem_bytes = 0
    total_mem_bytes = 0
    seen_all_ptrs: set[tuple[int, int]] = set()

    def _tensor_key(t: Any) -> tuple[Any, ...]:
        if getattr(t, "is_meta", False) or int(t.numel()) == 0:
            return ("id", id(t), int(t.numel()))
        return (t.device.type, int(t.data_ptr()), int(t.numel()))

    for p in model.parameters():
        key = _tensor_key(p)
        if key in seen_param_ptrs:
            continue
        seen_param_ptrs.add(key)
        seen_all_ptrs.add(key)
        n = int(p.numel())
        nbytes = n * int(p.element_size())
        total_params += n
        total_mem_bytes += nbytes
        if p.requires_grad:
            trainable_params += n
            trainable_mem_bytes += nbytes

    for buf in model.buffers():
        key = _tensor_key(buf)
        if key in seen_all_ptrs:
            continue
        seen_all_ptrs.add(key)
        total_mem_bytes += int(buf.numel()) * int(buf.element_size())

    quantized_elements = 0
    quantized_buf_bytes = 0
    mpo_count = 0
    butterfly_count = 0
    moe_count = 0
    ssm_count = 0
    all_entropies: list[float] = []
    angle_sq_sum = 0.0
    angle_count = 0
    ssm_radii: list[float] = []

    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MPOLinear" and hasattr(mod, "cores"):
            mpo_count += 1
            all_entropies.extend(_mpo_bond_entanglement_entropies(mod.cores))
        elif cls_name == "MPOLoRALinear" and hasattr(mod, "mpo_cores"):
            mpo_count += 1
            all_entropies.extend(_mpo_bond_entanglement_entropies(mod.mpo_cores))
        elif cls_name == "MPOQuantizedLoRALinear" and hasattr(mod, "mpo_cores"):
            mpo_count += 1
            quantized_elements += int(mod.in_features) * int(mod.out_features)
            quantized_buf_bytes += int(mod.qweight.numel() * mod.qweight.element_size())
            quantized_buf_bytes += int(mod.absmax.numel() * mod.absmax.element_size())
            all_entropies.extend(_mpo_bond_entanglement_entropies(mod.mpo_cores))
        elif cls_name == "ButterflyOFTLinear" and hasattr(mod, "stage_angles"):
            butterfly_count += 1
            for theta in mod.stage_angles:
                if getattr(theta, "is_meta", False):
                    continue
                t = theta.detach().float()
                angle_sq_sum += float((t * t).sum().item())
                angle_count += int(t.numel())
        elif cls_name == "QuantumButterflyMoE" and hasattr(mod, "expert_angles"):
            moe_count += 1
            butterfly_count += 1
            for exp_angles in mod.expert_angles:
                for theta in exp_angles:
                    if getattr(theta, "is_meta", False):
                        continue
                    t = theta.detach().float()
                    angle_sq_sum += float((t * t).sum().item())
                    angle_count += int(t.numel())
        elif cls_name == "TorchUnitarySpectralSSM" and hasattr(mod, "spectral_radius"):
            ssm_count += 1
            log_dt = getattr(mod, "log_dt", None)
            if log_dt is None or not getattr(log_dt, "is_meta", False):
                ssm_radii.append(float(mod.spectral_radius()))

    mean_entropy = float(sum(all_entropies) / len(all_entropies)) if all_entropies else 0.0
    max_entropy = float(max(all_entropies)) if all_entropies else 0.0
    rms_angle = math.sqrt(angle_sq_sum / angle_count) if angle_count > 0 else 0.0
    max_ssm_radius = max(ssm_radii) if ssm_radii else None

    return QuantumSpectralReport(
        total_parameters=int(total_params),
        trainable_parameters=int(trainable_params),
        quantized_weight_elements=int(quantized_elements),
        total_memory_bytes=int(total_mem_bytes),
        trainable_memory_bytes=int(trainable_mem_bytes),
        quantized_buffer_bytes=int(quantized_buf_bytes),
        mpo_module_count=int(mpo_count),
        butterfly_module_count=int(butterfly_count),
        moe_module_count=int(moe_count),
        ssm_module_count=int(ssm_count),
        mean_mpo_entanglement_entropy=mean_entropy,
        max_mpo_entanglement_entropy=max_entropy,
        butterfly_rms_angle=rms_angle,
        ssm_max_spectral_radius=max_ssm_radius,
    )


def _contract_mpo_zero_perm(
    torch: Any,
    F: Any,
    x: Any,
    cores: Sequence[Any],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    in_padded: int,
    out_padded: int,
    scaling: float = 1.0,
) -> Any:
    """Zero-materialization MPO contraction with n_rows on the innermost axis.

    Contracts the MPO cores directly against ``x`` without allocating a dense
    ``(out_features, in_features)`` adapter matrix and without permuting
    intermediate activation tensors between modes.
    """
    batch_shape = x.shape[:-1]
    n_modes = len(cores)
    if n_modes == 1:
        c0 = cores[0]
        if c0.dtype != x.dtype or c0.device != x.device:
            c0 = c0.to(device=x.device, dtype=x.dtype)
        w = c0.reshape(out_dims[0], in_dims[0])
        if out_padded > out_features or in_padded > in_features:
            w = w[:out_features, :in_features]
        if scaling != 1.0:
            w = w * scaling
        return F.linear(x, w)

    n_rows = int(x.numel() // in_features) if in_features > 0 else 0
    if n_rows == 0:
        return x.new_empty((*batch_shape, out_features))

    h = x.reshape(n_rows, in_features)
    if in_padded > in_features:
        h = F.pad(h, (0, in_padded - in_features))

    # Place n_rows on the innermost axis once so every mode contraction is contiguous
    h = h.t().contiguous()
    out_prod = 1
    rem_in = in_padded
    last_mode = n_modes - 1
    for k in range(n_modes):
        c = cores[k]
        if c.dtype != h.dtype or c.device != h.device:
            c = c.to(device=h.device, dtype=h.dtype)
        r_k, o_k, i_k, r_next = c.shape
        next_rem = rem_in // i_k
        c_2d = c.permute(1, 3, 0, 2).reshape(o_k * r_next, r_k * i_k)
        if k == last_mode and scaling != 1.0:
            c_2d = c_2d * scaling
        if out_prod == 1:
            h = torch.matmul(c_2d, h.reshape(r_k * i_k, next_rem * n_rows))
        else:
            h = torch.matmul(c_2d, h.reshape(out_prod, r_k * i_k, next_rem * n_rows))
        out_prod *= o_k
        rem_in = next_rem

    y = h.reshape(out_padded, n_rows)
    if out_padded > out_features:
        y = y[:out_features, :]
    return y.t().reshape(*batch_shape, out_features)


def _build_expert_butterfly_matrices(
    torch: Any,
    expert_angles: Sequence[Any],
    block_size: int,
    num_blocks: int,
    depth: int,
    device: Any,
    dtype: Any,
) -> Any:
    """Materialize exact ``(E, num_blocks, B, B)`` SO(B) rotation blocks for all experts."""
    num_experts = len(expert_angles)
    eye = torch.eye(block_size, device=device, dtype=dtype)
    rot = (
        eye.view(1, 1, block_size, block_size)
        .expand(num_experts, num_blocks, block_size, block_size)
        .clone()
    )
    for stage_idx in range(depth):
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        theta = torch.stack([exp[stage_idx] for exp in expert_angles], dim=0)
        if theta.device != device or theta.dtype != dtype:
            theta = theta.to(device=device, dtype=dtype)
        c = torch.cos(theta).unsqueeze(-1)
        s = torch.sin(theta).unsqueeze(-1)
        view = rot.reshape(num_experts, num_blocks, groups, 2, stride, block_size)
        r0 = view[..., 0, :, :]
        r1 = view[..., 1, :, :]
        y0 = c * r0 - s * r1
        y1 = s * r0 + c * r1
        rot = torch.stack((y0, y1), dim=-3).reshape(
            num_experts, num_blocks, block_size, block_size
        )
    return rot


def _apply_butterfly_moe_block_bmm(
    torch: Any,
    h_head: Any,
    expert_angles: Sequence[Any],
    idx_flat: Any,
    weights_flat: Any,
    block_size: int,
    num_blocks: int,
    depth: int,
) -> Any:
    """Batched block-matrix Butterfly MoE apply across all E experts with zero-permute reduction."""
    n_tokens = int(h_head.shape[0])
    num_experts = len(expert_angles)
    active_dim = num_blocks * block_size
    rot = _build_expert_butterfly_matrices(
        torch, expert_angles, block_size, num_blocks, depth, h_head.device, h_head.dtype
    )
    rot_t = rot.permute(1, 3, 0, 2).reshape(num_blocks, block_size, num_experts * block_size)
    h_b = h_head.reshape(n_tokens, num_blocks, block_size).permute(1, 0, 2)
    out_all = torch.bmm(h_b, rot_t).reshape(num_blocks * n_tokens, num_experts, block_size)
    w_sparse = h_head.new_zeros((n_tokens, num_experts))
    w_sparse.scatter_(1, idx_flat, weights_flat.to(dtype=h_head.dtype))
    w_exp = (
        w_sparse.unsqueeze(0)
        .expand(num_blocks, n_tokens, num_experts)
        .reshape(num_blocks * n_tokens, 1, num_experts)
    )
    return (
        torch.bmm(w_exp, out_all)
        .reshape(num_blocks, n_tokens, block_size)
        .transpose(0, 1)
        .reshape(n_tokens, active_dim)
    )


def _apply_butterfly_moe_grouped_bmm(
    torch: Any,
    h_head: Any,
    expert_angles: Sequence[Any],
    idx_flat: Any,
    weights_flat: Any,
    block_size: int,
    num_blocks: int,
    depth: int,
) -> Any:
    """Token-grouped expert block-matrix Butterfly MoE apply for large expert counts."""
    n_tokens, top_k = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    num_experts = len(expert_angles)
    active_dim = num_blocks * block_size
    rot = _build_expert_butterfly_matrices(
        torch, expert_angles, block_size, num_blocks, depth, h_head.device, h_head.dtype
    )
    flat_e = idx_flat.reshape(-1)
    flat_w = weights_flat.to(dtype=h_head.dtype).reshape(-1)
    tok_ids = torch.arange(n_tokens, device=h_head.device).unsqueeze(1).expand(n_tokens, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=False)
    sorted_e = flat_e[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
    h_blocks = h_head.reshape(n_tokens, num_blocks, block_size)
    h_sorted = h_blocks[sorted_tok]
    out_chunks = []
    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        h_e = h_sorted[offset : offset + cnt].permute(1, 0, 2)
        y_e = torch.bmm(h_e, rot[e].transpose(-1, -2)).permute(1, 0, 2).reshape(cnt, active_dim)
        out_chunks.append(y_e)
        offset += cnt
    y_sorted = torch.cat(out_chunks, dim=0) * sorted_w.unsqueeze(-1)
    out_head = h_head.new_zeros((n_tokens, active_dim))
    out_head.index_add_(0, sorted_tok, y_sorted)
    return out_head


def _apply_butterfly_moe_grouped_stages(
    torch: Any,
    h_head: Any,
    expert_angles: Sequence[Any],
    idx_flat: Any,
    weights_flat: Any,
    block_size: int,
    num_blocks: int,
    depth: int,
) -> Any:
    """Token-grouped O(d log B) Butterfly Givens stages for large block sizes."""
    n_tokens, top_k = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    num_experts = len(expert_angles)
    active_dim = num_blocks * block_size
    flat_e = idx_flat.reshape(-1)
    flat_w = weights_flat.to(dtype=h_head.dtype).reshape(-1)
    tok_ids = torch.arange(n_tokens, device=h_head.device).unsqueeze(1).expand(n_tokens, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=False)
    sorted_e = flat_e[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
    h_blocks = h_head.reshape(n_tokens, num_blocks, block_size)
    h_sorted = h_blocks[sorted_tok]

    # Precompute cos/sin tables across all experts once per stage
    stage_cs = []
    for stage_idx in range(depth):
        theta_e = torch.stack([exp[stage_idx] for exp in expert_angles], dim=0)
        if theta_e.device != h_head.device or theta_e.dtype != h_head.dtype:
            theta_e = theta_e.to(device=h_head.device, dtype=h_head.dtype)
        stage_cs.append((torch.cos(theta_e), torch.sin(theta_e)))

    out_chunks = []
    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        cur = h_sorted[offset : offset + cnt]
        for stage_idx in range(depth):
            stride = 1 << stage_idx
            groups = block_size // (2 * stride)
            c_e, s_e = stage_cs[stage_idx]
            c = c_e[e].unsqueeze(0)
            s = s_e[e].unsqueeze(0)
            view = cur.reshape(cnt, num_blocks, groups, 2, stride)
            x0 = view[..., 0, :]
            x1 = view[..., 1, :]
            y0 = c * x0 - s * x1
            y1 = s * x0 + c * x1
            cur = torch.stack((y0, y1), dim=-2).reshape(cnt, num_blocks, block_size)
        out_chunks.append(cur.reshape(cnt, active_dim))
        offset += cnt

    y_sorted = torch.cat(out_chunks, dim=0) * sorted_w.unsqueeze(-1)
    out_head = h_head.new_zeros((n_tokens, active_dim))
    out_head.index_add_(0, sorted_tok, y_sorted)
    return out_head


def _build_mpo_quantized_lora_linear_cls() -> type:
    torch, nn, F = _import_torch()

    class MPOQuantizedLoRALinear(nn.Module):
        """4-bit blockwise quantized linear base paired with an MPO-LoRA adapter.

        Stores the frozen base weight ``W_0`` in nibble-packed ``torch.uint8``
        format (2 weights per byte) using either the 16-level NF4 codebook or
        symmetric INT4 quantization, and adds a trainable Matrix Product Operator
        (MPO) low-bond-dimension residual adapter initialized to exact zero.
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            bond_dim: int = 4,
            n_modes: int | None = None,
            alpha: float = 8.0,
            dropout: float = 0.0,
            block_size: int = 64,
            quant_type: QuantType = "nf4",
            bias: bool = True,
            compute_dtype: Any = None,
            device: Any = None,
        ) -> None:
            super().__init__()
            self.in_features = _validate_positive_int(in_features, "in_features")
            self.out_features = _validate_positive_int(out_features, "out_features")
            self.bond_dim = _validate_positive_int(bond_dim, "bond_dim")
            self.alpha = _validate_real(alpha, "alpha", strictly_positive=True)
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p
            self.block_size = _validate_positive_int(block_size, "block_size", minimum=1)
            if quant_type not in ("nf4", "int4"):
                raise ValidationError(
                    f"quant_type must be 'nf4' or 'int4'; got {quant_type!r}."
                )
            self.quant_type: QuantType = quant_type
            self._compute_dtype = torch.float32 if compute_dtype is None else compute_dtype

            modes = _auto_mode_count(self.in_features, self.out_features, n_modes)
            self.in_dims = factorize_dimension(self.in_features, modes)
            self.out_dims = factorize_dimension(self.out_features, modes)
            self.n_modes = modes
            self.bond_dims = _mpo_bond_schedule(self.out_dims, self.in_dims, self.bond_dim)
            self.scaling = float(self.alpha) / float(self.bond_dim)
            self.dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

            self._in_padded = int(math.prod(self.in_dims))
            self._out_padded = int(math.prod(self.out_dims))
            numel = self.in_features * self.out_features
            n_packed = (numel + 1) // 2
            n_blocks = (numel + self.block_size - 1) // self.block_size
            self._numel = numel
            self._n_blocks = n_blocks
            self._weight_shape = (self.out_features, self.in_features)
            self._lut_i64_cache: Any = None
            self._lut_i64_device: Any = None
            # Default to exact zero weight representation (NF4 code 7 = 0.0, INT4 code 7 = 0.0)
            zero_byte = (7 << 4) | 7
            self.register_buffer(
                "qweight",
                torch.full((n_packed,), zero_byte, device=device, dtype=torch.uint8),
            )
            self.register_buffer(
                "absmax",
                torch.zeros((n_blocks,), device=device, dtype=torch.float32),
            )
            if bias:
                self.register_buffer(
                    "base_bias",
                    torch.zeros((self.out_features,), device=device, dtype=self._compute_dtype),
                )
            else:
                self.register_buffer("base_bias", None)

            cores = []
            for k in range(modes):
                r_l, r_r = self.bond_dims[k], self.bond_dims[k + 1]
                t = torch.empty(
                    (r_l, self.out_dims[k], self.in_dims[k], r_r),
                    device=device,
                    dtype=self._compute_dtype,
                )
                if k == modes - 1:
                    nn.init.zeros_(t)
                else:
                    std = 1.0 / math.sqrt(float(max(1, r_l * self.in_dims[k])))
                    nn.init.normal_(t, mean=0.0, std=std)
                cores.append(nn.Parameter(t))
            self.mpo_cores = nn.ParameterList(cores)

        @classmethod
        def from_linear(
            cls,
            linear: Any,
            *,
            bond_dim: int = 4,
            n_modes: int | None = None,
            alpha: float = 8.0,
            dropout: float = 0.0,
            block_size: int = 64,
            quant_type: QuantType = "nf4",
        ) -> Any:
            """Quantize a pretrained ``torch.nn.Linear`` and attach a zero-init MPO adapter."""
            if not isinstance(linear, nn.Linear):
                raise ValidationError(
                    f"MPOQuantizedLoRALinear.from_linear requires torch.nn.Linear; "
                    f"got {type(linear).__name__}."
                )
            layer = cls(
                linear.in_features,
                linear.out_features,
                bond_dim=bond_dim,
                n_modes=n_modes,
                alpha=alpha,
                dropout=dropout,
                block_size=block_size,
                quant_type=quant_type,
                bias=linear.bias is not None,
                compute_dtype=linear.weight.dtype,
                device=linear.weight.device,
            )
            with torch.no_grad():
                w = linear.weight.detach()
                if quant_type == "nf4":
                    packed, absmax, _ = quantize_nf4_blockwise(w, block_size=layer.block_size)
                else:
                    packed, absmax, _ = _quantize_int4_blockwise(w, block_size=layer.block_size)
                layer.qweight.copy_(packed)
                layer.absmax.copy_(absmax)
                if linear.bias is not None and layer.base_bias is not None:
                    layer.base_bias.copy_(linear.bias.detach())
            return layer

        @property
        def adapter_parameters(self) -> int:
            return int(sum(p.numel() for p in self.mpo_cores))

        def _effective_compute_dtype(self) -> Any:
            if len(self.mpo_cores) > 0:
                return self.mpo_cores[0].dtype
            return self._compute_dtype

        def _get_module_lut_i64(self) -> Any:
            device = self.qweight.device
            if self._lut_i64_cache is None or self._lut_i64_device != device:
                self._lut_i64_cache = _get_4bit_byte_lut_i64(torch, device, self.quant_type)
                self._lut_i64_device = device
            return self._lut_i64_cache

        def dequantize_base_weight(self, dtype: Any = None) -> Any:
            """Dequantize the frozen 4-bit base weight to a dense ``(out, in)`` matrix."""
            target_dtype = self._effective_compute_dtype() if dtype is None else dtype
            shape = self._weight_shape
            if getattr(self.qweight, "is_meta", False):
                return torch.empty(shape, device=self.qweight.device, dtype=target_dtype)
            if (
                not getattr(torch.compiler, "is_compiling", lambda: False)()
                and (self.qweight.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            ):
                from ._triton_hybrid import _should_use_triton, triton_nf4_dequantize

                if _should_use_triton(self.qweight):
                    return triton_nf4_dequantize(
                        self.qweight,
                        self.absmax,
                        shape,
                        block_size=self.block_size,
                        quant_type=self.quant_type,
                        dtype=target_dtype,
                    )
            lut_i64 = self._get_module_lut_i64()
            return _dequantize_4bit_lut_i64(
                torch,
                F,
                self.qweight.reshape(-1),
                self.absmax,
                shape,
                self._numel,
                self.block_size,
                self._n_blocks,
                target_dtype,
                lut_i64,
            )

        def delta_weight(self, dtype: Any = None) -> Any:
            """Materialize the dense ``(out_features, in_features)`` MPO-LoRA update."""
            target_dtype = self._effective_compute_dtype() if dtype is None else dtype
            w = _materialize_mpo_weight(
                self.mpo_cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                dtype=target_dtype,
                device=self.qweight.device,
            )
            return w * self.scaling

        def dequantize_merge(self) -> Any:
            """Return a standalone ``nn.Linear`` containing ``W_dequant + scaling * delta_W``."""
            eff_dtype = self._effective_compute_dtype()
            with torch.no_grad():
                w_merged = self.dequantize_base_weight(dtype=eff_dtype) + self.delta_weight(
                    dtype=eff_dtype
                )
                linear = nn.Linear(
                    self.in_features,
                    self.out_features,
                    bias=self.base_bias is not None,
                    device=w_merged.device,
                    dtype=w_merged.dtype,
                )
                linear.weight.copy_(w_merged)
                if self.base_bias is not None and linear.bias is not None:
                    linear.bias.copy_(self.base_bias.to(device=w_merged.device, dtype=w_merged.dtype))
            return linear

        def memory_footprint_bytes(self) -> dict[str, int | float]:
            """Report exact byte footprints and compression ratio vs ``float32`` ``nn.Linear``."""
            q_bytes = int(
                self.qweight.numel() * self.qweight.element_size()
                + self.absmax.numel() * self.absmax.element_size()
            )
            if self.base_bias is not None:
                q_bytes += int(self.base_bias.numel() * self.base_bias.element_size())
            adapter_bytes = int(sum(p.numel() * p.element_size() for p in self.mpo_cores))
            total_bytes = q_bytes + adapter_bytes
            fp32_elements = self.in_features * self.out_features + (
                self.out_features if self.base_bias is not None else 0
            )
            equiv_fp32_bytes = int(fp32_elements * 4)
            return {
                "quantized_base_bytes": q_bytes,
                "adapter_bytes": adapter_bytes,
                "total_bytes": total_bytes,
                "equivalent_fp32_bytes": equiv_fp32_bytes,
                "compression_ratio": float(equiv_fp32_bytes) / float(max(1, total_bytes)),
            }

        def forward(self, x: Any) -> Any:
            if x.ndim < 1 or int(x.shape[-1]) != self.in_features:
                raise ValidationError(
                    f"Expected input with last dimension {self.in_features}; "
                    f"got shape {tuple(x.shape)}."
                )
            out_dtype = _target_output_dtype(torch, x)
            bias = (
                self.base_bias.to(device=x.device, dtype=out_dtype)
                if self.base_bias is not None
                else None
            )
            x_cast = x if x.dtype == out_dtype else x.to(dtype=out_dtype)
            x_drop = self.dropout(x_cast) if self.dropout_p > 0.0 and self.training else x_cast
            if (
                not getattr(x_cast, "is_meta", False)
                and not getattr(self.qweight, "is_meta", False)
                and out_dtype != torch.float64
                and not getattr(torch.compiler, "is_compiling", lambda: False)()
                and (x_cast.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            ):
                from ._triton_hybrid import _should_use_triton, triton_nf4_linear

                if _should_use_triton(x_cast):
                    base_out = triton_nf4_linear(
                        x_cast,
                        self.qweight,
                        self.absmax,
                        self.out_features,
                        self.in_features,
                        block_size=self.block_size,
                        quant_type=self.quant_type,
                        bias=bias,
                    )
                    delta = _contract_mpo_zero_perm(
                        torch,
                        F,
                        x_drop,
                        self.mpo_cores,
                        self.in_dims,
                        self.out_dims,
                        self.in_features,
                        self.out_features,
                        self._in_padded,
                        self._out_padded,
                        self.scaling,
                    )
                    return base_out + delta

            w_base = self.dequantize_base_weight(dtype=out_dtype)
            base_out = F.linear(x_cast, w_base, bias)
            delta = _contract_mpo_zero_perm(
                torch,
                F,
                x_drop,
                self.mpo_cores,
                self.in_dims,
                self.out_dims,
                self.in_features,
                self.out_features,
                self._in_padded,
                self._out_padded,
                self.scaling,
            )
            return base_out + delta

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"quant_type={self.quant_type!r}, block_size={self.block_size}, "
                f"bond_dim={self.bond_dim}, alpha={self.alpha}, "
                f"adapter_params={self.adapter_parameters}"
            )

    MPOQuantizedLoRALinear.__name__ = "MPOQuantizedLoRALinear"
    MPOQuantizedLoRALinear.__qualname__ = "MPOQuantizedLoRALinear"
    return MPOQuantizedLoRALinear


def _build_quantum_butterfly_moe_cls() -> type:
    torch, nn, F = _import_torch()

    class QuantumButterflyMoE(nn.Module):
        """Sparse top-k Mixture-of-Experts with shared SwiGLU FFN and Butterfly SO(d) experts.

        Shares a single SwiGLU base feed-forward network across all experts and
        specializes each of the ``num_experts`` experts via a distinct
        ``O(d_model * log(block_size))`` special-orthogonal Butterfly Givens
        rotation ``R_e(theta_e) in SO(d_model)``, reducing parameter scaling from
        ``O(E * d^2)`` to ``O(d^2 + E * d log B)`` while preserving the singular
        value spectrum of the shared FFN representation.
        """

        def __init__(
            self,
            d_model: int,
            *,
            num_experts: int = 4,
            top_k: int = 2,
            ffn_mult: int = 4,
            block_size: int = 16,
            dropout: float = 0.0,
            router_jitter: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = _validate_positive_int(d_model, "d_model")
            self.num_experts = _validate_positive_int(num_experts, "num_experts")
            self.top_k = _validate_positive_int(top_k, "top_k")
            if self.top_k > self.num_experts:
                raise ValidationError(
                    f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})."
                )
            self.ffn_mult = _validate_positive_int(ffn_mult, "ffn_mult")
            req_block = _validate_positive_int(block_size, "block_size", minimum=2)
            if req_block & (req_block - 1) != 0:
                raise ValidationError(
                    f"block_size must be a power of 2 >= 2; got {req_block}."
                )
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p
            self.router_jitter = _validate_real(router_jitter, "router_jitter", minimum=0.0)

            if self.d_model < 2:
                self.block_size = 1
                self.depth = 0
                self.num_blocks = 0
            else:
                eff_block = req_block
                while eff_block > self.d_model and eff_block > 2:
                    eff_block //= 2
                self.block_size = eff_block
                self.depth = int(round(math.log2(self.block_size)))
                self.num_blocks = self.d_model // self.block_size

            self.d_ff = self.d_model * self.ffn_mult
            self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
            self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=False)
            self.w_up = nn.Linear(self.d_model, self.d_ff, bias=False)
            self.w_down = nn.Linear(self.d_ff, self.d_model, bias=False)
            self.dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

            experts = []
            for _ in range(self.num_experts):
                stages = []
                for stage_idx in range(self.depth):
                    stride = 1 << stage_idx
                    groups = self.block_size // (2 * stride)
                    theta = torch.empty((self.num_blocks, groups, stride))
                    nn.init.normal_(theta, mean=0.0, std=0.05)
                    stages.append(nn.Parameter(theta))
                experts.append(nn.ParameterList(stages))
            self.expert_angles = nn.ModuleList(experts)

        def parameter_comparison(self) -> dict[str, Any]:
            """Compare parameter count against an equivalent dense ``num_experts`` SwiGLU MoE."""
            router_params = int(self.router.weight.numel())
            shared_base_params = int(
                self.w_gate.weight.numel()
                + self.w_up.weight.numel()
                + self.w_down.weight.numel()
            )
            expert_butterfly_params = int(
                sum(p.numel() for exp in self.expert_angles for p in exp)
            )
            actual_params = router_params + shared_base_params + expert_butterfly_params
            dense_moe_params = router_params + self.num_experts * shared_base_params
            return {
                "actual_parameters": actual_params,
                "dense_moe_parameters": dense_moe_params,
                "router_parameters": router_params,
                "shared_base_parameters": shared_base_params,
                "expert_butterfly_parameters": expert_butterfly_params,
                "parameter_reduction_ratio": float(dense_moe_params) / float(max(1, actual_params)),
                "savings_fraction": 1.0 - float(actual_params) / float(max(1, dense_moe_params)),
            }

        def forward(self, x: Any, return_aux_loss: bool = False) -> Any:
            """Route ``(B, T, d_model)`` tokens through top-k Butterfly SO(d) experts."""
            if x.ndim != 3 or int(x.shape[-1]) != self.d_model:
                raise ValidationError(
                    f"Expected x of shape (B, T, {self.d_model}); got {tuple(x.shape)}."
                )
            bsz, seq_len, _ = x.shape
            out_dtype = _target_output_dtype(torch, x)
            if bsz == 0 or seq_len == 0:
                empty = x.new_empty((bsz, seq_len, self.d_model), dtype=out_dtype)
                if return_aux_loss:
                    return empty, x.new_zeros((), dtype=torch.float32)
                return empty

            n_tokens = int(bsz * seq_len)
            x_flat = x.reshape(n_tokens, self.d_model)

            router_in = x_flat
            if self.training and self.router_jitter > 0.0:
                noise = torch.empty_like(router_in).uniform_(
                    1.0 - self.router_jitter, 1.0 + self.router_jitter
                )
                router_in = router_in * noise

            logits = self.router(router_in)
            probs_flat = F.softmax(logits.float(), dim=-1)
            topk_probs, idx_flat = torch.topk(probs_flat, k=self.top_k, dim=-1)
            weights_flat = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            # Switch-Transformer load-balancing loss: E * sum_e (f_e * P_e)
            if getattr(idx_flat, "is_meta", False):
                one_hot = F.one_hot(idx_flat, num_classes=self.num_experts).float()
                f_e = one_hot.sum(dim=(0, 1)) / float(n_tokens * self.top_k)
            else:
                f_e = torch.bincount(
                    idx_flat.reshape(-1), minlength=self.num_experts
                ).to(dtype=probs_flat.dtype) / float(n_tokens * self.top_k)
            p_e = probs_flat.mean(dim=0)
            aux_loss = float(self.num_experts) * torch.sum(f_e * p_e)

            # Shared SwiGLU FFN executed once per token in 2D
            gate_proj = self.w_gate(x_flat)
            up_proj = self.w_up(x_flat)
            use_triton_ops = (
                not getattr(gate_proj, "is_meta", False)
                and gate_proj.dtype != torch.float64
                and not getattr(torch.compiler, "is_compiling", lambda: False)()
                and (gate_proj.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            )
            if use_triton_ops:
                from ._triton_hybrid import (
                    _should_use_triton,
                    triton_batched_butterfly_apply,
                    triton_swiglu,
                )

                use_triton_ops = _should_use_triton(gate_proj)

            if use_triton_ops:
                hidden = triton_swiglu(gate_proj, up_proj)
            else:
                hidden = F.silu(gate_proj) * up_proj
            h_flat = self.w_down(self.dropout(hidden))
            if h_flat.dtype != out_dtype:
                h_flat = h_flat.to(dtype=out_dtype)

            if self.depth == 0 or self.num_blocks == 0:
                out = h_flat.reshape(bsz, seq_len, self.d_model)
            elif use_triton_ops and out_dtype != torch.float64:
                stage_tables = [
                    torch.stack([exp[stage_idx] for exp in self.expert_angles], dim=0)
                    for stage_idx in range(self.depth)
                ]
                rotated = triton_batched_butterfly_apply(
                    h_flat, stage_tables, idx_flat, self.block_size, validate_indices=False
                )
                w = weights_flat.to(dtype=out_dtype).unsqueeze(-1)
                out = (rotated * w).sum(dim=1).reshape(bsz, seq_len, self.d_model)
            else:
                active_dim = self.num_blocks * self.block_size
                h_head = h_flat if active_dim == self.d_model else h_flat[:, :active_dim]
                if getattr(h_flat, "is_meta", False) or (
                    self.block_size <= 32 and self.num_experts <= 16
                ):
                    out_head = _apply_butterfly_moe_block_bmm(
                        torch,
                        h_head,
                        self.expert_angles,
                        idx_flat,
                        weights_flat,
                        self.block_size,
                        self.num_blocks,
                        self.depth,
                    )
                elif self.block_size <= 32:
                    out_head = _apply_butterfly_moe_grouped_bmm(
                        torch,
                        h_head,
                        self.expert_angles,
                        idx_flat,
                        weights_flat,
                        self.block_size,
                        self.num_blocks,
                        self.depth,
                    )
                else:
                    out_head = _apply_butterfly_moe_grouped_stages(
                        torch,
                        h_head,
                        self.expert_angles,
                        idx_flat,
                        weights_flat,
                        self.block_size,
                        self.num_blocks,
                        self.depth,
                    )

                if active_dim < self.d_model:
                    out_tail = h_flat[:, active_dim:] * weights_flat.to(dtype=out_dtype).sum(
                        dim=1, keepdim=True
                    )
                    out_flat = torch.cat((out_head, out_tail), dim=-1)
                else:
                    out_flat = out_head
                out = out_flat.reshape(bsz, seq_len, self.d_model)

            if return_aux_loss:
                return out, aux_loss
            return out

        def extra_repr(self) -> str:
            return (
                f"d_model={self.d_model}, num_experts={self.num_experts}, "
                f"top_k={self.top_k}, ffn_mult={self.ffn_mult}, "
                f"block_size={self.block_size}, depth={self.depth}, "
                f"dropout={self.dropout_p}"
            )

    QuantumButterflyMoE.__name__ = "QuantumButterflyMoE"
    QuantumButterflyMoE.__qualname__ = "QuantumButterflyMoE"
    return QuantumButterflyMoE


_BUILDERS = {
    "MPOQuantizedLoRALinear": _build_mpo_quantized_lora_linear_cls,
    "QuantumButterflyMoE": _build_quantum_butterfly_moe_cls,
}


def _get_cached_class(name: str) -> type:
    cls = _CLASS_CACHE.get(name)
    if cls is None:
        cls = _BUILDERS[name]()
        _CLASS_CACHE[name] = cls
    return cls


def __getattr__(name: str) -> Any:
    if name in _BUILDERS:
        cls = _get_cached_class(name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
