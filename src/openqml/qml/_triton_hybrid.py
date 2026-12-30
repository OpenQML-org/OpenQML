"""Fused Triton GPU kernels for quantum-classical hybrid AI primitives.

Implements hardware-oriented GPU kernels with automatic PyTorch CPU fallback for:

- ``triton_butterfly_orthogonal_apply``: Fused butterfly ``SO(d)`` Givens-rotation
  circuit matching ``ButterflyOFTLinear`` pairing conventions, with forward, inverse,
  and exact analytical backward pass in ``O(d log B)`` work.
- ``triton_unitary_ssm_scan``: Fused damped-unitary complex diagonal state-space scan
  ``h_t = lambda * h_{t-1} + u_t`` accumulated in ``float32`` registers across
  ``(batch, d_state)`` blocks with exact reverse-mode adjoint backward scan.
- ``triton_born_fidelity_attention``: Flash-style tiled online-softmax Born-rule
  quantum fidelity attention ``softmax_j(tau * |<psi_i | psi_j>|^2)`` in SRAM tiles
  without materializing the ``T x T`` attention matrix in global memory.
- ``triton_nf4_dequantize``: Fused blockwise 4-bit NormalFloat (NF4) and symmetric
  INT4 nibble-unpacking and dequantization in a single coalesced pass with zero
  intermediate unpacked index tensors.
- ``triton_rmsnorm``: Fused row-wise Root Mean Square Layer Normalization with
  optional fused residual addition (``x + residual``) computed in ``float32``
  registers with single-pass forward (``out``, optional ``residual_out``, ``rstd``)
  and fused analytical backward (``dx``, ``dw``, ``dresidual``).
- ``triton_chunkwise_causal_attention``: FlashLinearAttention-style chunkwise
  causal positive-feature / Born-rule linear attention tiled into ``BLOCK_T``
  SRAM chunks with intra-chunk causal dot products and inter-chunk running
  KV-state ``S`` accumulation (avoiding 5D ``(B, H, T, d_k, d_v)`` HBM tensors)
  and fused reverse-mode chunkwise backward pass.
- ``triton_nf4_linear``: Fused 4-bit weight-only dequantize-in-SRAM GEMM
  (``Y = X @ dequant(W)^T + bias``) for NF4 and symmetric INT4 weights with fused
  ``dX`` backward pass and zero materialized dequantized weight matrix in HBM.
- ``triton_swiglu``: Single-pass fused ``silu(gate) * up`` forward and analytical
  backward kernel without storing intermediate ``silu(gate)`` activations.
- ``triton_batched_butterfly_apply``: Fused per-token routed Butterfly ``SO(d)``
  Givens-rotation kernel reading directly from the ``(E, n_pairs)`` expert angle
  table without materializing gathered ``(N, K, n_pairs)`` angle tensors.

Both ``torch`` and ``triton`` are imported strictly lazily so importing this module
never eagerly loads heavy runtime dependencies.
"""

from __future__ import annotations

import importlib.util
import math
import os
from collections.abc import Sequence
from typing import Any

from ..errors import MissingDependencyError, ValidationError

__all__ = [
    "triton_batched_butterfly_apply",
    "triton_born_fidelity_attention",
    "triton_butterfly_orthogonal_apply",
    "triton_hybrid_backend_info",
    "triton_nf4_dequantize",
    "triton_nf4_linear",
    "triton_rmsnorm",
    "triton_swiglu",
    "triton_unitary_ssm_scan",
]

# Exact 16-level 4-bit NormalFloat (NF4) quantile codebook matching ecosystem_advanced.py.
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
_INT4_CODEBOOK: tuple[float, ...] = tuple((i - 7.0) / 7.0 for i in range(16))

_TRITON_KERNELS: dict[str, Any] | None = None
_AUTOGRAD_FUNCS: dict[str, type] | None = None
_TORCH_MOD: Any = None
_TRITON_MOD: tuple[Any, Any] | None = None
_TRITON_AVAILABLE: bool | None = None
_TORCH_AVAILABLE: bool | None = None
_CODEBOOK_LUT_CACHE: dict[tuple[str, str], Any] = {}


def _import_torch() -> Any:
    global _TORCH_MOD
    if _TORCH_MOD is not None:
        return _TORCH_MOD
    try:
        import torch

        _TORCH_MOD = torch
        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for OpenQML hybrid GPU kernels. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _import_triton() -> tuple[Any, Any]:
    global _TRITON_MOD
    if _TRITON_MOD is not None:
        return _TRITON_MOD
    try:
        import triton
        import triton.language as tl

        _TRITON_MOD = (triton, tl)
        return triton, tl
    except ImportError as exc:
        raise MissingDependencyError(
            "Triton is required for GPU kernel execution. "
            "Install Triton or run on CPU to use the PyTorch fallback."
        ) from exc


def _is_triton_available() -> bool:
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        _TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None
    return _TRITON_AVAILABLE


def _is_torch_available() -> bool:
    global _TORCH_AVAILABLE
    if _TORCH_AVAILABLE is None:
        _TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
    return _TORCH_AVAILABLE


def _get_codebook_lut(torch: Any, quant_type: str, device: Any) -> Any:
    key = (quant_type, str(device))
    lut = _CODEBOOK_LUT_CACHE.get(key)
    if lut is None:
        codebook = _NF4_CODEBOOK if quant_type == "nf4" else _INT4_CODEBOOK
        lut = torch.tensor(codebook, device=device, dtype=torch.float32)
        _CODEBOOK_LUT_CACHE[key] = lut
    return lut


def _triton_store_dtype(torch: Any, target_dtype: Any) -> Any:
    if target_dtype == torch.bfloat16 and os.environ.get("TRITON_INTERPRET") == "1":
        return torch.float32
    return target_dtype


def _should_use_triton(tensor: Any) -> bool:
    if getattr(tensor, "is_meta", False):
        return False
    if str(getattr(tensor, "dtype", "")) == "torch.float64":
        return False
    if not _is_triton_available():
        return False
    return bool(tensor.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1"


def triton_hybrid_backend_info() -> dict[str, Any]:
    """Report PyTorch/Triton availability and the active execution backend."""
    torch_available = _is_torch_available()
    triton_available = _is_triton_available()
    triton_interpret = os.environ.get("TRITON_INTERPRET") == "1"

    cuda_available = False
    torch_version: str | None = None
    triton_version: str | None = None

    if torch_available:
        torch = _import_torch()
        torch_version = str(getattr(torch, "__version__", ""))
        cuda_available = bool(torch.cuda.is_available())

    if triton_available:
        triton, _ = _import_triton()
        triton_version = str(getattr(triton, "__version__", ""))

    if triton_available and triton_interpret:
        active_backend = "triton_interpret"
    elif triton_available and cuda_available:
        active_backend = "cuda_triton"
    else:
        active_backend = "torch_fallback"

    return {
        "torch_available": torch_available,
        "triton_available": triton_available,
        "cuda_available": cuda_available,
        "triton_interpret": triton_interpret,
        "active_backend": active_backend,
        "torch_version": torch_version,
        "triton_version": triton_version,
    }


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, complex)) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    if strictly_positive and val <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {val!r}.")
    return val


def _get_triton_kernels() -> dict[str, Any]:
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    triton, tl = _import_triton()

    @triton.jit
    def _butterfly_givens_stage_kernel(
        x_ptr,
        y_ptr,
        theta_ptr,
        n_rows,
        active_dim,
        n_pairs,
        BLOCK_SIZE: tl.constexpr,
        STRIDE: tl.constexpr,
        SIGN: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)

        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        r_mask = r_offs < n_rows
        p_mask = p_offs < n_pairs

        half_block: tl.constexpr = BLOCK_SIZE // 2
        b_idx = p_offs // half_block
        local_p = p_offs % half_block
        g_idx = local_p // STRIDE
        s_idx = local_p % STRIDE

        col0 = b_idx * BLOCK_SIZE + g_idx * (2 * STRIDE) + s_idx
        col1 = col0 + STRIDE

        theta = tl.load(theta_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32) * SIGN
        c = tl.cos(theta)[None, :]
        s = tl.sin(theta)[None, :]

        mask_2d = r_mask[:, None] & p_mask[None, :]
        row_base = r_offs[:, None] * active_dim

        x0 = tl.load(x_ptr + row_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + row_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1

        tl.store(y_ptr + row_base + col0[None, :], y0, mask=mask_2d)
        tl.store(y_ptr + row_base + col1[None, :], y1, mask=mask_2d)

    @triton.jit
    def _butterfly_givens_stage_bwd_kernel(
        y_ptr,
        gy_ptr,
        theta_ptr,
        x_prev_ptr,
        gx_prev_ptr,
        dtheta_partial_ptr,
        n_rows,
        active_dim,
        n_pairs,
        BLOCK_SIZE: tl.constexpr,
        STRIDE: tl.constexpr,
        SIGN: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)

        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        r_mask = r_offs < n_rows
        p_mask = p_offs < n_pairs

        half_block: tl.constexpr = BLOCK_SIZE // 2
        b_idx = p_offs // half_block
        local_p = p_offs % half_block
        g_idx = local_p // STRIDE
        s_idx = local_p % STRIDE

        col0 = b_idx * BLOCK_SIZE + g_idx * (2 * STRIDE) + s_idx
        col1 = col0 + STRIDE

        theta = tl.load(theta_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32) * SIGN
        c = tl.cos(theta)[None, :]
        s = tl.sin(theta)[None, :]

        mask_2d = r_mask[:, None] & p_mask[None, :]
        row_base = r_offs[:, None] * active_dim

        y0 = tl.load(y_ptr + row_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        y1 = tl.load(y_ptr + row_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        gy0 = tl.load(gy_ptr + row_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        gy1 = tl.load(gy_ptr + row_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        # Invert orthogonal rotation to recover stage input and backpropagate gradient
        x0 = c * y0 + s * y1
        x1 = -s * y0 + c * y1
        gx0 = c * gy0 + s * gy1
        gx1 = -s * gy0 + c * gy1

        tl.store(x_prev_ptr + row_base + col0[None, :], x0, mask=mask_2d)
        tl.store(x_prev_ptr + row_base + col1[None, :], x1, mask=mask_2d)
        tl.store(gx_prev_ptr + row_base + col0[None, :], gx0, mask=mask_2d)
        tl.store(gx_prev_ptr + row_base + col1[None, :], gx1, mask=mask_2d)

        # dL/dtheta = sign * sum_r (gy1 * y0 - gy0 * y1)
        dtheta_elem = tl.where(mask_2d, SIGN * (gy1 * y0 - gy0 * y1), 0.0)
        dtheta_block = tl.sum(dtheta_elem, axis=0)
        tl.store(dtheta_partial_ptr + pid_r * n_pairs + p_offs, dtheta_block, mask=p_mask)

    @triton.jit
    def _unitary_ssm_scan_fwd_kernel(
        u_re_ptr,
        u_im_ptr,
        lam_re_ptr,
        lam_im_ptr,
        h0_re_ptr,
        h0_im_ptr,
        h_re_ptr,
        h_im_ptr,
        seq_len,
        d_state,
        stride_ub,
        stride_ut,
        stride_hb,
        stride_ht,
        HAS_U_IM: tl.constexpr,
        HAS_H0_RE: tl.constexpr,
        HAS_H0_IM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_state

        lam_re = tl.load(lam_re_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        lam_im = tl.load(lam_im_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if HAS_H0_RE:
            h_re = tl.load(h0_re_ptr + pid_b * d_state + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
        else:
            h_re = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if HAS_H0_IM:
            h_im = tl.load(h0_im_ptr + pid_b * d_state + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
        else:
            h_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

        u_base = pid_b * stride_ub + d_offs
        h_base = pid_b * stride_hb + d_offs

        for t in range(seq_len):
            u_idx = u_base + t * stride_ut.to(tl.int64)
            h_idx = h_base + t * stride_ht.to(tl.int64)

            u_re = tl.load(u_re_ptr + u_idx, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_U_IM:
                u_im = tl.load(u_im_ptr + u_idx, mask=d_mask, other=0.0).to(tl.float32)
            else:
                u_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

            next_re = lam_re * h_re - lam_im * h_im + u_re
            next_im = lam_re * h_im + lam_im * h_re + u_im
            h_re = next_re
            h_im = next_im

            tl.store(h_re_ptr + h_idx, h_re, mask=d_mask)
            tl.store(h_im_ptr + h_idx, h_im, mask=d_mask)

    @triton.jit
    def _unitary_ssm_scan_bwd_kernel(
        gh_re_ptr,
        gh_im_ptr,
        h_re_ptr,
        h_im_ptr,
        lam_re_ptr,
        lam_im_ptr,
        h0_re_ptr,
        h0_im_ptr,
        gu_re_ptr,
        gu_im_ptr,
        glam_re_partial_ptr,
        glam_im_partial_ptr,
        gh0_re_ptr,
        gh0_im_ptr,
        seq_len,
        d_state,
        stride_b,
        stride_t,
        HAS_U_IM: tl.constexpr,
        HAS_H0_RE: tl.constexpr,
        HAS_H0_IM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_state

        lam_re = tl.load(lam_re_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        lam_im = tl.load(lam_im_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        adj_re = tl.zeros((BLOCK_D,), dtype=tl.float32)
        adj_im = tl.zeros((BLOCK_D,), dtype=tl.float32)
        glam_re = tl.zeros((BLOCK_D,), dtype=tl.float32)
        glam_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

        base = pid_b * stride_b + d_offs

        for t_rev in range(seq_len):
            t = seq_len.to(tl.int64) - 1 - t_rev
            idx = base + t * stride_t

            gh_re = tl.load(gh_re_ptr + idx, mask=d_mask, other=0.0).to(tl.float32)
            gh_im = tl.load(gh_im_ptr + idx, mask=d_mask, other=0.0).to(tl.float32)

            # Adjoint recurrence: a_t = g_{h,t} + conj(lambda) * a_{t+1}
            cur_re = gh_re + lam_re * adj_re + lam_im * adj_im
            cur_im = gh_im - lam_im * adj_re + lam_re * adj_im
            adj_re = cur_re
            adj_im = cur_im

            tl.store(gu_re_ptr + idx, adj_re, mask=d_mask)
            if HAS_U_IM:
                tl.store(gu_im_ptr + idx, adj_im, mask=d_mask)

            if t > 0:
                prev_idx = base + (t - 1) * stride_t
                h_prev_re = tl.load(h_re_ptr + prev_idx, mask=d_mask, other=0.0).to(tl.float32)
                h_prev_im = tl.load(h_im_ptr + prev_idx, mask=d_mask, other=0.0).to(tl.float32)
            else:
                if HAS_H0_RE:
                    h_prev_re = tl.load(
                        h0_re_ptr + pid_b * d_state + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                else:
                    h_prev_re = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if HAS_H0_IM:
                    h_prev_im = tl.load(
                        h0_im_ptr + pid_b * d_state + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                else:
                    h_prev_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

            glam_re += adj_re * h_prev_re + adj_im * h_prev_im
            glam_im += adj_im * h_prev_re - adj_re * h_prev_im

        tl.store(glam_re_partial_ptr + pid_b * d_state + d_offs, glam_re, mask=d_mask)
        tl.store(glam_im_partial_ptr + pid_b * d_state + d_offs, glam_im, mask=d_mask)

        if HAS_H0_RE:
            gh0_re = lam_re * adj_re + lam_im * adj_im
            tl.store(gh0_re_ptr + pid_b * d_state + d_offs, gh0_re, mask=d_mask)
        if HAS_H0_IM:
            gh0_im = -lam_im * adj_re + lam_re * adj_im
            tl.store(gh0_im_ptr + pid_b * d_state + d_offs, gh0_im, mask=d_mask)

    @triton.jit
    def _born_fidelity_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        lse_ptr,
        seq_q,
        seq_k,
        head_dim,
        stride_q_bh,
        stride_q_t,
        stride_k_bh,
        stride_k_t,
        stride_v_bh,
        stride_v_t,
        stride_o_bh,
        stride_o_t,
        stride_lse_bh,
        tau,
        eps,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        q_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        q_mask = q_offs < seq_q
        d_mask = d_offs < head_dim

        q_base = pid_bh * stride_q_bh
        q_ptrs = q_ptr + q_base + q_offs[:, None] * stride_q_t + d_offs[None, :]
        q_tile = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        q_inv_norm = 1.0 / tl.sqrt(tl.sum(q_tile * q_tile, axis=1) + eps)
        psi_q = q_tile * q_inv_norm[:, None]

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        k_base = pid_bh * stride_k_bh
        v_base = pid_bh * stride_v_bh
        k_end = tl.minimum(seq_k, (pid_m + 1) * BLOCK_M) if CAUSAL else seq_k

        for start_n in range(0, k_end, BLOCK_N):
            k_offs = start_n + tl.arange(0, BLOCK_N).to(tl.int64)
            k_mask = k_offs < seq_k

            k_ptrs = k_ptr + k_base + k_offs[:, None] * stride_k_t + d_offs[None, :]
            k_tile = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(
                tl.float32
            )
            k_inv_norm = 1.0 / tl.sqrt(tl.sum(k_tile * k_tile, axis=1) + eps)
            psi_k = k_tile * k_inv_norm[:, None]

            ip = tl.dot(psi_q, tl.trans(psi_k), input_precision="ieee")
            scores = tau * (ip * ip)

            valid = k_mask[None, :]
            if CAUSAL:
                valid = valid & (k_offs[None, :] <= q_offs[:, None])
            scores = tl.where(valid, scores, -float("inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = v_ptr + v_base + k_offs[:, None] * stride_v_t + d_offs[None, :]
            v_tile = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc = acc * alpha[:, None] + tl.dot(p, v_tile, input_precision="ieee")
            m_i = m_new

        out = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))

        o_base = pid_bh * stride_o_bh
        o_ptrs = out_ptr + o_base + q_offs[:, None] * stride_o_t + d_offs[None, :]
        tl.store(o_ptrs, out, mask=q_mask[:, None] & d_mask[None, :])
        tl.store(lse_ptr + pid_bh * stride_lse_bh + q_offs, lse, mask=q_mask)

    @triton.jit
    def _nf4_dequantize_kernel(
        packed_ptr,
        absmax_ptr,
        lut_ptr,
        out_ptr,
        numel,
        n_bytes,
        BLOCK_SIZE_Q: tl.constexpr,
        EVEN_Q_BLOCK: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        byte_offs = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        byte_mask = byte_offs < n_bytes

        packed = tl.load(packed_ptr + byte_offs, mask=byte_mask, other=0).to(tl.int32)
        hi = (packed >> 4) & 0x0F
        lo = packed & 0x0F

        val_hi = tl.load(lut_ptr + hi, mask=byte_mask, other=0.0).to(tl.float32)
        val_lo = tl.load(lut_ptr + lo, mask=byte_mask, other=0.0).to(tl.float32)

        idx0 = byte_offs * 2
        idx1 = idx0 + 1
        mask0 = idx0 < numel
        mask1 = idx1 < numel

        blk0 = idx0 // BLOCK_SIZE_Q
        scale0 = tl.load(absmax_ptr + blk0, mask=mask0, other=0.0).to(tl.float32)
        if EVEN_Q_BLOCK:
            scale1 = scale0
        else:
            blk1 = idx1 // BLOCK_SIZE_Q
            scale1 = tl.load(absmax_ptr + blk1, mask=mask1, other=0.0).to(tl.float32)

        out0 = val_hi * scale0
        out1 = val_lo * scale1

        tl.store(out_ptr + idx0, out0, mask=mask0)
        tl.store(out_ptr + idx1, out1, mask=mask1)

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        res_out_ptr,
        rstd_ptr,
        stride_x_row,
        stride_res_row,
        stride_out_row,
        stride_res_out_row,
        n_cols,
        eps,
        HAS_RESIDUAL: tl.constexpr,
        STORE_RESIDUAL: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        x_row_ptr = x_ptr + row_idx * stride_x_row.to(tl.int64)
        out_row_ptr = out_ptr + row_idx * stride_out_row.to(tl.int64)

        if SINGLE_BLOCK:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < n_cols
            h = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                res = tl.load(
                    res_ptr + row_idx * stride_res_row.to(tl.int64) + cols, mask=mask, other=0.0
                ).to(tl.float32)
                h = h + res
            if STORE_RESIDUAL:
                tl.store(
                    res_out_ptr + row_idx * stride_res_out_row.to(tl.int64) + cols, h, mask=mask
                )
            mean_sq = tl.sum(h * h, axis=0) / n_cols
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + row_idx, rstd)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = h * rstd * w
            tl.store(out_row_ptr + cols, y, mask=mask)
        else:
            sum_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for col_start in range(0, n_cols, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = cols < n_cols
                h = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    res = tl.load(
                        res_ptr + row_idx * stride_res_row.to(tl.int64) + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    h = h + res
                if STORE_RESIDUAL:
                    tl.store(
                        res_out_ptr + row_idx * stride_res_out_row.to(tl.int64) + cols, h, mask=mask
                    )
                sum_sq += h * h
            mean_sq = tl.sum(sum_sq, axis=0) / n_cols
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + row_idx, rstd)
            for col_start in range(0, n_cols, BLOCK_D):
                cols = col_start + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = cols < n_cols
                if STORE_RESIDUAL:
                    h = tl.load(
                        res_out_ptr + row_idx * stride_res_out_row.to(tl.int64) + cols,
                        mask=mask,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    h = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    if HAS_RESIDUAL:
                        res = tl.load(
                            res_ptr + row_idx * stride_res_row.to(tl.int64) + cols,
                            mask=mask,
                            other=0.0,
                        ).to(tl.float32)
                        h = h + res
                w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                y = h * rstd * w
                tl.store(out_row_ptr + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        dh_out_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        stride_x_row,
        stride_dy_row,
        stride_dh_out_row,
        stride_dx_row,
        n_rows,
        n_cols,
        num_progs,
        HAS_DH_OUT: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)

        if SINGLE_BLOCK:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < n_cols
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

            for row_idx in range(pid, n_rows, num_progs):
                x = tl.load(
                    x_ptr + row_idx * stride_x_row.to(tl.int64) + cols, mask=mask, other=0.0
                ).to(tl.float32)
                dy = tl.load(
                    dy_ptr + row_idx * stride_dy_row.to(tl.int64) + cols, mask=mask, other=0.0
                ).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

                x_hat = x * rstd
                wdy = dy * w
                c = tl.sum(wdy * x_hat, axis=0) / n_cols
                dx = rstd * (wdy - x_hat * c)
                if HAS_DH_OUT:
                    dh_out = tl.load(
                        dh_out_ptr + row_idx * stride_dh_out_row.to(tl.int64) + cols,
                        mask=mask,
                        other=0.0,
                    ).to(tl.float32)
                    dx = dx + dh_out

                tl.store(dx_ptr + row_idx * stride_dx_row.to(tl.int64) + cols, dx, mask=mask)
                dw_acc += dy * x_hat

            tl.store(dw_partial_ptr + pid * n_cols + cols, dw_acc, mask=mask)
        else:
            for row_idx in range(pid, n_rows, num_progs):
                rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)
                c_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for col_start in range(0, n_cols, BLOCK_D):
                    cols = col_start + tl.arange(0, BLOCK_D).to(tl.int64)
                    mask = cols < n_cols
                    x = tl.load(
                        x_ptr + row_idx * stride_x_row.to(tl.int64) + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    dy = tl.load(
                        dy_ptr + row_idx * stride_dy_row.to(tl.int64) + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    c_acc += dy * w * (x * rstd)
                c = tl.sum(c_acc, axis=0) / n_cols

                for col_start in range(0, n_cols, BLOCK_D):
                    cols = col_start + tl.arange(0, BLOCK_D).to(tl.int64)
                    mask = cols < n_cols
                    x = tl.load(
                        x_ptr + row_idx * stride_x_row.to(tl.int64) + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    dy = tl.load(
                        dy_ptr + row_idx * stride_dy_row.to(tl.int64) + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    x_hat = x * rstd
                    dx = rstd * (dy * w - x_hat * c)
                    if HAS_DH_OUT:
                        dh_out = tl.load(
                            dh_out_ptr + row_idx * stride_dh_out_row.to(tl.int64) + cols,
                            mask=mask,
                            other=0.0,
                        ).to(tl.float32)
                        dx = dx + dh_out
                    tl.store(dx_ptr + row_idx * stride_dx_row.to(tl.int64) + cols, dx, mask=mask)
                    dw_prev = tl.load(dw_partial_ptr + pid * n_cols + cols, mask=mask, other=0.0)
                    tl.store(dw_partial_ptr + pid * n_cols + cols, dw_prev + dy * x_hat, mask=mask)

    @triton.jit
    def _nf4_linear_fwd_kernel(
        x_ptr,
        packed_ptr,
        absmax_ptr,
        lut_ptr,
        bias_ptr,
        y_ptr,
        m_rows,
        n_out,
        k_in,
        stride_xm,
        stride_xk,
        stride_ym,
        stride_yn,
        BLOCK_SIZE_Q: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < m_rows
        n_mask = n_offs < n_out

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        k_in_i64 = k_in.to(tl.int64)
        bsize_i64: tl.constexpr = BLOCK_SIZE_Q
        n_offs_i64 = n_offs.to(tl.int64)

        for k_start in range(0, k_in, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < k_in

            x_ptrs = x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(
                tl.float32
            )

            w_mask = n_mask[:, None] & k_mask[None, :]
            flat_idx = n_offs_i64[:, None] * k_in_i64 + k_offs[None, :].to(tl.int64)
            byte_idx = flat_idx >> 1
            is_odd = flat_idx & 1

            packed_byte = tl.load(packed_ptr + byte_idx, mask=w_mask, other=0).to(tl.int32)
            code = tl.where(is_odd == 0, (packed_byte >> 4) & 0x0F, packed_byte & 0x0F)
            val = tl.load(lut_ptr + code, mask=w_mask, other=0.0).to(tl.float32)

            blk_idx = flat_idx // bsize_i64
            scale = tl.load(absmax_ptr + blk_idx, mask=w_mask, other=0.0).to(tl.float32)
            w_tile = tl.where(w_mask, val * scale, 0.0)

            acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")

        if HAS_BIAS:
            bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        y_ptrs = y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :] * stride_yn
        tl.store(y_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _nf4_linear_bwd_dx_kernel(
        dy_ptr,
        packed_ptr,
        absmax_ptr,
        lut_ptr,
        dx_ptr,
        m_rows,
        n_out,
        k_in,
        stride_dym,
        stride_dyn,
        stride_dxm,
        stride_dxk,
        BLOCK_SIZE_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        m_mask = m_offs < m_rows
        k_mask = k_offs < k_in

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        k_in_i64 = k_in.to(tl.int64)
        bsize_i64: tl.constexpr = BLOCK_SIZE_Q
        k_offs_i64 = k_offs.to(tl.int64)

        for n_start in range(0, n_out, BLOCK_N):
            n_offs = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < n_out

            dy_ptrs = dy_ptr + m_offs[:, None] * stride_dym + n_offs[None, :] * stride_dyn
            dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(
                tl.float32
            )

            w_mask = n_mask[:, None] & k_mask[None, :]
            flat_idx = n_offs[:, None].to(tl.int64) * k_in_i64 + k_offs_i64[None, :]
            byte_idx = flat_idx >> 1
            is_odd = flat_idx & 1

            packed_byte = tl.load(packed_ptr + byte_idx, mask=w_mask, other=0).to(tl.int32)
            code = tl.where(is_odd == 0, (packed_byte >> 4) & 0x0F, packed_byte & 0x0F)
            val = tl.load(lut_ptr + code, mask=w_mask, other=0.0).to(tl.float32)

            blk_idx = flat_idx // bsize_i64
            scale = tl.load(absmax_ptr + blk_idx, mask=w_mask, other=0.0).to(tl.float32)
            w_tile = tl.where(w_mask, val * scale, 0.0)

            acc += tl.dot(dy_tile, w_tile, input_precision="ieee")

        dx_ptrs = dx_ptr + m_offs[:, None] * stride_dxm + k_offs[None, :] * stride_dxk
        tl.store(dx_ptrs, acc, mask=m_mask[:, None] & k_mask[None, :])

    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        numel,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        dout_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        numel,
        COMPUTE_DGATE: tl.constexpr,
        COMPUTE_DUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)

        if COMPUTE_DUP:
            dup = dout * (g * sig)
            tl.store(dup_ptr + offs, dup, mask=mask)
        if COMPUTE_DGATE:
            u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dgate = dout * u * sig * (1.0 + g * (1.0 - sig))
            tl.store(dgate_ptr + offs, dgate, mask=mask)

    @triton.jit
    def _batched_butterfly_stage_fwd_kernel(
        x_ptr,
        y_ptr,
        theta_table_ptr,
        expert_idx_ptr,
        n_rows,
        active_dim,
        n_pairs,
        BLOCK_SIZE: tl.constexpr,
        STRIDE: tl.constexpr,
        SIGN: tl.constexpr,
        X_ROW_DIV: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)

        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        r_mask = r_offs < n_rows
        p_mask = p_offs < n_pairs
        mask_2d = r_mask[:, None] & p_mask[None, :]

        half_block: tl.constexpr = BLOCK_SIZE // 2
        b_idx = p_offs // half_block
        local_p = p_offs % half_block
        g_idx = local_p // STRIDE
        s_idx = local_p % STRIDE

        col0 = b_idx * BLOCK_SIZE + g_idx * (2 * STRIDE) + s_idx
        col1 = col0 + STRIDE

        e_ids = tl.load(expert_idx_ptr + r_offs, mask=r_mask, other=0).to(tl.int64)
        theta_ptrs = theta_table_ptr + e_ids[:, None] * n_pairs + p_offs[None, :]
        theta = tl.load(theta_ptrs, mask=mask_2d, other=0.0).to(tl.float32) * SIGN
        c = tl.cos(theta)
        s = tl.sin(theta)

        x_rows = r_offs // X_ROW_DIV
        x_base = x_rows[:, None] * active_dim
        y_base = r_offs[:, None] * active_dim

        x0 = tl.load(x_ptr + x_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1

        tl.store(y_ptr + y_base + col0[None, :], y0, mask=mask_2d)
        tl.store(y_ptr + y_base + col1[None, :], y1, mask=mask_2d)

    @triton.jit
    def _batched_butterfly_stage_bwd_kernel(
        y_ptr,
        gy_ptr,
        theta_table_ptr,
        expert_idx_ptr,
        x_prev_ptr,
        gx_prev_ptr,
        dtheta_partial_ptr,
        n_rows,
        num_experts,
        active_dim,
        n_pairs,
        BLOCK_SIZE: tl.constexpr,
        STRIDE: tl.constexpr,
        SIGN: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)

        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        r_mask = r_offs < n_rows
        p_mask = p_offs < n_pairs
        mask_2d = r_mask[:, None] & p_mask[None, :]

        half_block: tl.constexpr = BLOCK_SIZE // 2
        b_idx = p_offs // half_block
        local_p = p_offs % half_block
        g_idx = local_p // STRIDE
        s_idx = local_p % STRIDE

        col0 = b_idx * BLOCK_SIZE + g_idx * (2 * STRIDE) + s_idx
        col1 = col0 + STRIDE

        e_ids = tl.load(expert_idx_ptr + r_offs, mask=r_mask, other=0).to(tl.int64)
        theta_ptrs = theta_table_ptr + e_ids[:, None] * n_pairs + p_offs[None, :]
        theta = tl.load(theta_ptrs, mask=mask_2d, other=0.0).to(tl.float32) * SIGN
        c = tl.cos(theta)
        s = tl.sin(theta)

        row_base = r_offs[:, None] * active_dim
        y0 = tl.load(y_ptr + row_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        y1 = tl.load(y_ptr + row_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        gy0 = tl.load(gy_ptr + row_base + col0[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        gy1 = tl.load(gy_ptr + row_base + col1[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        x0 = c * y0 + s * y1
        x1 = -s * y0 + c * y1
        gx0 = c * gy0 + s * gy1
        gx1 = -s * gy0 + c * gy1

        tl.store(x_prev_ptr + row_base + col0[None, :], x0, mask=mask_2d)
        tl.store(x_prev_ptr + row_base + col1[None, :], x1, mask=mask_2d)
        tl.store(gx_prev_ptr + row_base + col0[None, :], gx0, mask=mask_2d)
        tl.store(gx_prev_ptr + row_base + col1[None, :], gx1, mask=mask_2d)

        dtheta_elem = SIGN * (gy1 * y0 - gy0 * y1)
        for e in range(num_experts):
            e_mask = mask_2d & (e_ids[:, None] == e)
            dtheta_e = tl.sum(tl.where(e_mask, dtheta_elem, 0.0), axis=0)
            tl.store(
                dtheta_partial_ptr + (pid_r * num_experts + e) * n_pairs + p_offs,
                dtheta_e,
                mask=p_mask,
            )

    @triton.jit
    def _chunkwise_causal_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        den_ptr,
        s_states_ptr,
        z_states_ptr,
        seq_len,
        n_chunks,
        head_dim_k,
        head_dim_v,
        stride_q_bh,
        stride_q_t,
        stride_k_bh,
        stride_k_t,
        stride_v_bh,
        stride_v_t,
        stride_o_bh,
        stride_o_t,
        stride_den_bh,
        stride_s_bh,
        stride_s_c,
        stride_s_k,
        stride_z_bh,
        stride_z_c,
        eps,
        NORMALIZE: tl.constexpr,
        STORE_STATES: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)

        t_local = tl.arange(0, BLOCK_T)
        k_offs = tl.arange(0, BLOCK_K)
        v_offs = tl.arange(0, BLOCK_V)
        k_mask = k_offs < head_dim_k
        v_mask = v_offs < head_dim_v
        kv_mask = k_mask[:, None] & v_mask[None, :]
        tri_mask = t_local[:, None] >= t_local[None, :]

        q_base = q_ptr + pid_bh * stride_q_bh
        k_base = k_ptr + pid_bh * stride_k_bh
        v_base = v_ptr + pid_bh * stride_v_bh
        o_base = out_ptr + pid_bh * stride_o_bh
        den_base = den_ptr + pid_bh * stride_den_bh
        s_base = s_states_ptr + pid_bh * stride_s_bh
        z_base = z_states_ptr + pid_bh * stride_z_bh

        s_state = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)
        z_state = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for c_idx in range(n_chunks):
            c_start = c_idx * tl.full((), BLOCK_T, tl.int64)
            t_offs = c_start + t_local
            t_mask = t_offs < seq_len
            tk_mask = t_mask[:, None] & k_mask[None, :]
            tv_mask = t_mask[:, None] & v_mask[None, :]

            if STORE_STATES:
                s_ptrs = (
                    s_base
                    + c_idx * stride_s_c.to(tl.int64)
                    + k_offs[:, None].to(tl.int64) * stride_s_k
                    + v_offs[None, :]
                )
                tl.store(s_ptrs, s_state, mask=kv_mask)
                if NORMALIZE:
                    z_ptrs = z_base + c_idx * stride_z_c.to(tl.int64) + k_offs
                    tl.store(z_ptrs, z_state, mask=k_mask)

            q_c = tl.load(
                q_base + t_offs[:, None] * stride_q_t + k_offs[None, :],
                mask=tk_mask,
                other=0.0,
            ).to(tl.float32)
            k_c = tl.load(
                k_base + t_offs[:, None] * stride_k_t + k_offs[None, :],
                mask=tk_mask,
                other=0.0,
            ).to(tl.float32)
            v_c = tl.load(
                v_base + t_offs[:, None] * stride_v_t + v_offs[None, :],
                mask=tv_mask,
                other=0.0,
            ).to(tl.float32)

            # Intra-chunk causal dot product in SRAM
            scores = tl.dot(q_c, tl.trans(k_c), input_precision="ieee")
            c_mask = tri_mask & t_mask[:, None] & t_mask[None, :]
            scores = tl.where(c_mask, scores, 0.0)

            num_intra = tl.dot(scores, v_c, input_precision="ieee")
            num_inter = tl.dot(q_c, s_state, input_precision="ieee")
            num = num_intra + num_inter

            if NORMALIZE:
                den_intra = tl.sum(scores, axis=1)
                den_inter = tl.sum(q_c * z_state[None, :], axis=1)
                den = den_intra + den_inter + eps
                out_c = num / den[:, None]
                tl.store(den_base + t_offs, den, mask=t_mask)
            else:
                out_c = num

            tl.store(
                o_base + t_offs[:, None] * stride_o_t + v_offs[None, :],
                out_c,
                mask=tv_mask,
            )

            # Update inter-chunk running KV-state and key-sum state in SRAM
            s_state = s_state + tl.dot(tl.trans(k_c), v_c, input_precision="ieee")
            if NORMALIZE:
                z_state = z_state + tl.sum(k_c, axis=0)

    @triton.jit
    def _chunkwise_causal_attn_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        den_ptr,
        do_ptr,
        s_states_ptr,
        z_states_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        seq_len,
        n_chunks,
        head_dim_k,
        head_dim_v,
        stride_q_bh,
        stride_q_t,
        stride_k_bh,
        stride_k_t,
        stride_v_bh,
        stride_v_t,
        stride_o_bh,
        stride_o_t,
        stride_den_bh,
        stride_do_bh,
        stride_do_t,
        stride_s_bh,
        stride_s_c,
        stride_s_k,
        stride_z_bh,
        stride_z_c,
        stride_dq_bh,
        stride_dq_t,
        stride_dk_bh,
        stride_dk_t,
        stride_dv_bh,
        stride_dv_t,
        NORMALIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)

        t_local = tl.arange(0, BLOCK_T)
        k_offs = tl.arange(0, BLOCK_K)
        v_offs = tl.arange(0, BLOCK_V)
        k_mask = k_offs < head_dim_k
        v_mask = v_offs < head_dim_v
        kv_mask = k_mask[:, None] & v_mask[None, :]
        tri_mask = t_local[:, None] >= t_local[None, :]

        q_base = q_ptr + pid_bh * stride_q_bh
        k_base = k_ptr + pid_bh * stride_k_bh
        v_base = v_ptr + pid_bh * stride_v_bh
        o_base = out_ptr + pid_bh * stride_o_bh
        den_base = den_ptr + pid_bh * stride_den_bh
        do_base = do_ptr + pid_bh * stride_do_bh
        s_base = s_states_ptr + pid_bh * stride_s_bh
        z_base = z_states_ptr + pid_bh * stride_z_bh
        dq_base = dq_ptr + pid_bh * stride_dq_bh
        dk_base = dk_ptr + pid_bh * stride_dk_bh
        dv_base = dv_ptr + pid_bh * stride_dv_bh

        ds_state = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)
        dz_state = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for c_rev in range(n_chunks):
            c_idx = n_chunks - 1 - c_rev
            c_start = c_idx * tl.full((), BLOCK_T, tl.int64)
            t_offs = c_start + t_local
            t_mask = t_offs < seq_len
            tk_mask = t_mask[:, None] & k_mask[None, :]
            tv_mask = t_mask[:, None] & v_mask[None, :]

            q_c = tl.load(
                q_base + t_offs[:, None] * stride_q_t + k_offs[None, :],
                mask=tk_mask,
                other=0.0,
            ).to(tl.float32)
            k_c = tl.load(
                k_base + t_offs[:, None] * stride_k_t + k_offs[None, :],
                mask=tk_mask,
                other=0.0,
            ).to(tl.float32)
            v_c = tl.load(
                v_base + t_offs[:, None] * stride_v_t + v_offs[None, :],
                mask=tv_mask,
                other=0.0,
            ).to(tl.float32)
            do_c = tl.load(
                do_base + t_offs[:, None] * stride_do_t + v_offs[None, :],
                mask=tv_mask,
                other=0.0,
            ).to(tl.float32)

            s_c = tl.load(
                s_base
                + c_idx * stride_s_c.to(tl.int64)
                + k_offs[:, None].to(tl.int64) * stride_s_k
                + v_offs[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)

            if NORMALIZE:
                out_c = tl.load(
                    o_base + t_offs[:, None] * stride_o_t + v_offs[None, :],
                    mask=tv_mask,
                    other=0.0,
                ).to(tl.float32)
                den_c = tl.load(den_base + t_offs, mask=t_mask, other=1.0).to(tl.float32)
                inv_den = tl.where(t_mask, 1.0 / den_c, 0.0)
                g_num = do_c * inv_den[:, None]
                g_den = -tl.sum(do_c * out_c, axis=1) * inv_den
                z_c = tl.load(
                    z_base + c_idx * stride_z_c.to(tl.int64) + k_offs, mask=k_mask, other=0.0
                ).to(tl.float32)
            else:
                g_num = do_c
                g_den = tl.zeros((BLOCK_T,), dtype=tl.float32)
                z_c = tl.zeros((BLOCK_K,), dtype=tl.float32)

            # Recompute intra-chunk causal scores in SRAM
            scores = tl.dot(q_c, tl.trans(k_c), input_precision="ieee")
            c_mask = tri_mask & t_mask[:, None] & t_mask[None, :]
            scores = tl.where(c_mask, scores, 0.0)

            d_scores = tl.dot(g_num, tl.trans(v_c), input_precision="ieee")
            if NORMALIZE:
                d_scores = d_scores + g_den[:, None]
            d_scores = tl.where(c_mask, d_scores, 0.0)

            # Gradients for q_c, k_c, v_c combining intra-chunk and inter-chunk terms
            dq_c = tl.dot(d_scores, k_c, input_precision="ieee") + tl.dot(
                g_num, tl.trans(s_c), input_precision="ieee"
            )
            if NORMALIZE:
                dq_c = dq_c + g_den[:, None] * z_c[None, :]

            dk_c = tl.dot(tl.trans(d_scores), q_c, input_precision="ieee") + tl.dot(
                v_c, tl.trans(ds_state), input_precision="ieee"
            )
            if NORMALIZE:
                dk_c = dk_c + dz_state[None, :]

            dv_c = tl.dot(tl.trans(scores), g_num, input_precision="ieee") + tl.dot(
                k_c, ds_state, input_precision="ieee"
            )

            tl.store(
                dq_base + t_offs[:, None] * stride_dq_t + k_offs[None, :],
                dq_c,
                mask=tk_mask,
            )
            tl.store(
                dk_base + t_offs[:, None] * stride_dk_t + k_offs[None, :],
                dk_c,
                mask=tk_mask,
            )
            tl.store(
                dv_base + t_offs[:, None] * stride_dv_t + v_offs[None, :],
                dv_c,
                mask=tv_mask,
            )

            # Update reverse adjoint states for earlier chunks
            ds_state = ds_state + tl.dot(tl.trans(q_c), g_num, input_precision="ieee")
            if NORMALIZE:
                dz_state = dz_state + tl.sum(q_c * g_den[:, None], axis=0)

    _TRITON_KERNELS = {
        "butterfly_fwd": _butterfly_givens_stage_kernel,
        "butterfly_bwd": _butterfly_givens_stage_bwd_kernel,
        "batched_butterfly_fwd": _batched_butterfly_stage_fwd_kernel,
        "batched_butterfly_bwd": _batched_butterfly_stage_bwd_kernel,
        "ssm_fwd": _unitary_ssm_scan_fwd_kernel,
        "ssm_bwd": _unitary_ssm_scan_bwd_kernel,
        "born_attn_fwd": _born_fidelity_attn_fwd_kernel,
        "nf4_dequant": _nf4_dequantize_kernel,
        "nf4_linear_fwd": _nf4_linear_fwd_kernel,
        "nf4_linear_bwd_dx": _nf4_linear_bwd_dx_kernel,
        "rmsnorm_fwd": _rmsnorm_fwd_kernel,
        "rmsnorm_bwd": _rmsnorm_bwd_dx_kernel,
        "swiglu_fwd": _swiglu_fwd_kernel,
        "swiglu_bwd": _swiglu_bwd_kernel,
        "chunkwise_causal_fwd": _chunkwise_causal_attn_fwd_kernel,
        "chunkwise_causal_bwd": _chunkwise_causal_attn_bwd_kernel,
    }
    return _TRITON_KERNELS


def _get_autograd_funcs() -> dict[str, type]:
    global _AUTOGRAD_FUNCS
    if _AUTOGRAD_FUNCS is not None:
        return _AUTOGRAD_FUNCS

    torch = _import_torch()

    class _ButterflyOrthogonalFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            block_size: int,
            inverse: bool,
            *stage_tensors: Any,
        ) -> Any:
            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            fwd_kernel = kernels["butterfly_fwd"]

            orig_shape = x.shape
            orig_dtype = x.dtype
            dim = int(orig_shape[-1])
            n_blocks = dim // block_size
            active_dim = n_blocks * block_size
            n_pairs = active_dim // 2
            depth = len(stage_tensors)

            x_2d = x.reshape(-1, dim)
            n_rows = int(x_2d.shape[0])
            if n_rows == 0 or n_blocks == 0 or depth == 0:
                ctx.empty = True
                ctx.num_stages = depth
                return x.clone()

            ctx.empty = False
            ctx.block_size = block_size
            ctx.inverse = inverse
            ctx.orig_shape = orig_shape
            ctx.orig_dtype = orig_dtype
            ctx.stage_shapes = tuple(tuple(t.shape) for t in stage_tensors)
            ctx.stage_dtypes = tuple(t.dtype for t in stage_tensors)

            buf_a = x_2d[:, :active_dim].to(dtype=torch.float32).contiguous().clone()
            buf_b = torch.empty_like(buf_a)

            block_r = 32 if n_rows >= 32 else max(1, 1 << (n_rows - 1).bit_length())
            block_p = 32 if n_pairs >= 32 else max(1, 1 << (n_pairs - 1).bit_length())
            grid = (triton.cdiv(n_rows, block_r), triton.cdiv(n_pairs, block_p))
            sign = -1.0 if inverse else 1.0

            stage_order = list(range(depth - 1, -1, -1)) if inverse else list(range(depth))
            theta_flats: list[Any] = [None] * depth

            for stage_idx in stage_order:
                stride = 1 << stage_idx
                theta_flat = (
                    stage_tensors[stage_idx]
                    .detach()
                    .to(device=buf_a.device, dtype=torch.float32)
                    .reshape(n_pairs)
                    .contiguous()
                )
                theta_flats[stage_idx] = theta_flat
                fwd_kernel[grid](
                    buf_a,
                    buf_b,
                    theta_flat,
                    n_rows,
                    active_dim,
                    n_pairs,
                    BLOCK_SIZE=block_size,
                    STRIDE=stride,
                    SIGN=sign,
                    BLOCK_R=block_r,
                    BLOCK_P=block_p,
                )
                buf_a, buf_b = buf_b, buf_a

            ctx.save_for_backward(buf_a, *theta_flats)

            head_out = buf_a.to(dtype=orig_dtype)
            if active_dim < dim:
                out_2d = torch.cat((head_out, x_2d[:, active_dim:]), dim=-1)
            else:
                out_2d = head_out
            return out_2d.reshape(orig_shape)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            if getattr(ctx, "empty", False):
                return (grad_out.clone(), None, None) + (None,) * ctx.num_stages

            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            bwd_kernel = kernels["butterfly_bwd"]

            saved = ctx.saved_tensors
            y_cur = saved[0].contiguous().clone()
            theta_flats = saved[1:]

            block_size = ctx.block_size
            inverse = ctx.inverse
            orig_shape = ctx.orig_shape
            orig_dtype = ctx.orig_dtype
            dim = int(orig_shape[-1])
            n_blocks = dim // block_size
            active_dim = n_blocks * block_size
            n_pairs = active_dim // 2
            depth = len(theta_flats)

            go_2d = grad_out.reshape(-1, dim)
            n_rows = int(go_2d.shape[0])

            gy_cur = go_2d[:, :active_dim].to(dtype=torch.float32).contiguous().clone()
            x_prev = torch.empty_like(y_cur)
            gx_prev = torch.empty_like(gy_cur)

            block_r = 32 if n_rows >= 32 else max(1, 1 << (n_rows - 1).bit_length())
            block_p = 32 if n_pairs >= 32 else max(1, 1 << (n_pairs - 1).bit_length())
            num_r_blocks = triton.cdiv(n_rows, block_r)
            grid = (num_r_blocks, triton.cdiv(n_pairs, block_p))
            sign = -1.0 if inverse else 1.0

            dtheta_partial = torch.empty(
                (num_r_blocks, n_pairs), device=y_cur.device, dtype=torch.float32
            )

            # Reverse of forward execution order
            bwd_order = list(range(depth)) if inverse else list(range(depth - 1, -1, -1))
            grad_thetas: list[Any] = [None] * depth

            for stage_idx in bwd_order:
                stride = 1 << stage_idx
                theta_flat = theta_flats[stage_idx]
                bwd_kernel[grid](
                    y_cur,
                    gy_cur,
                    theta_flat,
                    x_prev,
                    gx_prev,
                    dtheta_partial,
                    n_rows,
                    active_dim,
                    n_pairs,
                    BLOCK_SIZE=block_size,
                    STRIDE=stride,
                    SIGN=sign,
                    BLOCK_R=block_r,
                    BLOCK_P=block_p,
                )
                dtheta = dtheta_partial.sum(dim=0).reshape(ctx.stage_shapes[stage_idx])
                grad_thetas[stage_idx] = dtheta.to(dtype=ctx.stage_dtypes[stage_idx])
                y_cur, x_prev = x_prev, y_cur
                gy_cur, gx_prev = gx_prev, gy_cur

            gx_head = gy_cur.to(dtype=orig_dtype)
            if active_dim < dim:
                gx_2d = torch.cat((gx_head, go_2d[:, active_dim:].to(dtype=orig_dtype)), dim=-1)
            else:
                gx_2d = gx_head
            grad_x = gx_2d.reshape(orig_shape)
            return (grad_x, None, None, *grad_thetas)

    class _UnitarySSMScanFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            u_real: Any,
            u_imag: Any | None,
            lam_real: Any,
            lam_imag: Any,
            h0_real: Any | None,
            h0_imag: Any | None,
        ) -> tuple[Any, Any]:
            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            fwd_kernel = kernels["ssm_fwd"]

            bsz, seq_len, d_state = u_real.shape
            out_dtype = u_real.dtype
            device = u_real.device

            has_u_im = u_imag is not None
            has_h0_re = h0_real is not None
            has_h0_im = h0_imag is not None

            u_re_c = u_real.contiguous()
            u_im_c = u_imag.contiguous() if has_u_im else u_re_c
            lam_re_c = lam_real.to(device=device, dtype=torch.float32).contiguous()
            lam_im_c = lam_imag.to(device=device, dtype=torch.float32).contiguous()
            h0_re_c = (
                h0_real.to(device=device, dtype=torch.float32).contiguous()
                if has_h0_re
                else lam_re_c
            )
            h0_im_c = (
                h0_imag.to(device=device, dtype=torch.float32).contiguous()
                if has_h0_im
                else lam_im_c
            )

            h_re_f32 = torch.empty((bsz, seq_len, d_state), device=device, dtype=torch.float32)
            h_im_f32 = torch.empty((bsz, seq_len, d_state), device=device, dtype=torch.float32)

            block_d = min(128, max(16, 1 << (d_state - 1).bit_length()))
            grid = (bsz, triton.cdiv(d_state, block_d))

            fwd_kernel[grid](
                u_re_c,
                u_im_c,
                lam_re_c,
                lam_im_c,
                h0_re_c,
                h0_im_c,
                h_re_f32,
                h_im_f32,
                seq_len,
                d_state,
                u_re_c.stride(0),
                u_re_c.stride(1),
                h_re_f32.stride(0),
                h_re_f32.stride(1),
                HAS_U_IM=has_u_im,
                HAS_H0_RE=has_h0_re,
                HAS_H0_IM=has_h0_im,
                BLOCK_D=block_d,
            )

            ctx.has_u_im = has_u_im
            ctx.has_h0_re = has_h0_re
            ctx.has_h0_im = has_h0_im
            ctx.u_re_dtype = u_real.dtype
            ctx.u_im_dtype = u_imag.dtype if has_u_im else None
            ctx.lam_re_dtype = lam_real.dtype
            ctx.lam_im_dtype = lam_imag.dtype
            ctx.h0_re_dtype = h0_real.dtype if has_h0_re else None
            ctx.h0_im_dtype = h0_imag.dtype if has_h0_im else None
            ctx.save_for_backward(
                h_re_f32,
                h_im_f32,
                lam_re_c,
                lam_im_c,
                h0_re_c if has_h0_re else torch.empty(0, device=device, dtype=torch.float32),
                h0_im_c if has_h0_im else torch.empty(0, device=device, dtype=torch.float32),
            )

            return h_re_f32.to(dtype=out_dtype), h_im_f32.to(dtype=out_dtype)

        @staticmethod
        def backward(ctx: Any, grad_h_re: Any, grad_h_im: Any) -> tuple[Any, ...]:
            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            bwd_kernel = kernels["ssm_bwd"]

            h_re_f32, h_im_f32, lam_re_c, lam_im_c, h0_re_saved, h0_im_saved = ctx.saved_tensors
            bsz, seq_len, d_state = h_re_f32.shape
            device = h_re_f32.device

            gh_re = (
                torch.zeros_like(h_re_f32)
                if grad_h_re is None
                else grad_h_re.to(device=device, dtype=torch.float32).contiguous()
            )
            gh_im = (
                torch.zeros_like(h_im_f32)
                if grad_h_im is None
                else grad_h_im.to(device=device, dtype=torch.float32).contiguous()
            )

            gu_re = torch.empty((bsz, seq_len, d_state), device=device, dtype=torch.float32)
            gu_im = (
                torch.empty((bsz, seq_len, d_state), device=device, dtype=torch.float32)
                if ctx.has_u_im
                else gu_re
            )
            glam_re_partial = torch.empty((bsz, d_state), device=device, dtype=torch.float32)
            glam_im_partial = torch.empty((bsz, d_state), device=device, dtype=torch.float32)
            gh0_re = (
                torch.empty((bsz, d_state), device=device, dtype=torch.float32)
                if ctx.has_h0_re
                else glam_re_partial
            )
            gh0_im = (
                torch.empty((bsz, d_state), device=device, dtype=torch.float32)
                if ctx.has_h0_im
                else glam_im_partial
            )

            h0_re_ptr = h0_re_saved if ctx.has_h0_re else lam_re_c
            h0_im_ptr = h0_im_saved if ctx.has_h0_im else lam_im_c

            block_d = min(128, max(16, 1 << (d_state - 1).bit_length()))
            grid = (bsz, triton.cdiv(d_state, block_d))

            bwd_kernel[grid](
                gh_re,
                gh_im,
                h_re_f32,
                h_im_f32,
                lam_re_c,
                lam_im_c,
                h0_re_ptr,
                h0_im_ptr,
                gu_re,
                gu_im,
                glam_re_partial,
                glam_im_partial,
                gh0_re,
                gh0_im,
                seq_len,
                d_state,
                h_re_f32.stride(0),
                h_re_f32.stride(1),
                HAS_U_IM=ctx.has_u_im,
                HAS_H0_RE=ctx.has_h0_re,
                HAS_H0_IM=ctx.has_h0_im,
                BLOCK_D=block_d,
            )

            out_gu_re = gu_re.to(dtype=ctx.u_re_dtype)
            out_gu_im = gu_im.to(dtype=ctx.u_im_dtype) if ctx.has_u_im else None
            out_glam_re = glam_re_partial.sum(dim=0).to(dtype=ctx.lam_re_dtype)
            out_glam_im = glam_im_partial.sum(dim=0).to(dtype=ctx.lam_im_dtype)
            out_gh0_re = gh0_re.to(dtype=ctx.h0_re_dtype) if ctx.has_h0_re else None
            out_gh0_im = gh0_im.to(dtype=ctx.h0_im_dtype) if ctx.has_h0_im else None
            return out_gu_re, out_gu_im, out_glam_re, out_glam_im, out_gh0_re, out_gh0_im

    class _BornFidelityAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Any,
            k: Any,
            v: Any,
            tau: float,
            causal: bool,
            eps: float,
        ) -> Any:
            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            fwd_kernel = kernels["born_attn_fwd"]

            bsz, heads, seq_q, head_dim = q.shape
            seq_k = int(k.shape[2])
            out_dtype = q.dtype
            device = q.device

            q_3d = q.reshape(bsz * heads, seq_q, head_dim).contiguous()
            k_3d = k.reshape(bsz * heads, seq_k, head_dim).contiguous()
            v_3d = v.reshape(bsz * heads, seq_k, head_dim).contiguous()

            out_f32 = torch.empty(
                (bsz * heads, seq_q, head_dim), device=device, dtype=torch.float32
            )
            lse = torch.empty((bsz * heads, seq_q), device=device, dtype=torch.float32)

            block_m = 32 if seq_q >= 32 else 16
            block_n = 32 if seq_k >= 32 else 16
            block_d = max(16, triton.next_power_of_2(head_dim))
            grid = (bsz * heads, triton.cdiv(seq_q, block_m))

            fwd_kernel[grid](
                q_3d,
                k_3d,
                v_3d,
                out_f32,
                lse,
                seq_q,
                seq_k,
                head_dim,
                q_3d.stride(0),
                q_3d.stride(1),
                k_3d.stride(0),
                k_3d.stride(1),
                v_3d.stride(0),
                v_3d.stride(1),
                out_f32.stride(0),
                out_f32.stride(1),
                lse.stride(0),
                tau,
                eps,
                CAUSAL=causal,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
            )

            out_4d_f32 = out_f32.reshape(bsz, heads, seq_q, head_dim)
            lse_3d = lse.reshape(bsz, heads, seq_q)
            ctx.tau = tau
            ctx.causal = causal
            ctx.eps = eps
            ctx.save_for_backward(q, k, v, out_4d_f32, lse_3d)
            return out_4d_f32.to(dtype=out_dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            q, k, v, out_f32, lse = ctx.saved_tensors
            tau = ctx.tau
            causal = ctx.causal
            eps = ctx.eps

            bsz, heads, seq_q, head_dim = q.shape
            seq_k = int(k.shape[2])
            device = q.device

            q_f = q.float()
            k_f = k.float()
            v_f = v.float()
            go_f = grad_out.float()

            inv_nq = torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + eps)
            inv_nk = torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + eps)
            psi_q = q_f * inv_nq
            psi_k = k_f * inv_nk

            delta = (go_f * out_f32).sum(dim=-1, keepdim=True)  # (B, H, T_q, 1)

            g_psi_q = torch.zeros_like(psi_q)
            g_psi_k = torch.zeros_like(psi_k)
            g_v = torch.zeros_like(v_f)

            tile_m = 64
            tile_n = 64

            for q_start in range(0, seq_q, tile_m):
                q_end = min(seq_q, q_start + tile_m)
                pq_tile = psi_q[:, :, q_start:q_end, :]
                go_tile = go_f[:, :, q_start:q_end, :]
                lse_tile = lse[:, :, q_start:q_end].unsqueeze(-1)
                delta_tile = delta[:, :, q_start:q_end, :]

                k_limit = min(seq_k, q_end) if causal else seq_k
                q_idx = torch.arange(q_start, q_end, device=device).unsqueeze(-1)

                for k_start in range(0, k_limit, tile_n):
                    k_end = min(k_limit, k_start + tile_n)
                    pk_tile = psi_k[:, :, k_start:k_end, :]
                    v_tile = v_f[:, :, k_start:k_end, :]

                    ip = torch.matmul(pq_tile, pk_tile.transpose(-2, -1))
                    scores = tau * (ip * ip)

                    if causal:
                        k_idx = torch.arange(k_start, k_end, device=device).unsqueeze(0)
                        valid = k_idx <= q_idx
                        p = torch.where(
                            valid.unsqueeze(0).unsqueeze(0),
                            torch.exp(scores - lse_tile),
                            torch.zeros_like(scores),
                        )
                    else:
                        p = torch.exp(scores - lse_tile)

                    g_v[:, :, k_start:k_end, :] += torch.matmul(p.transpose(-2, -1), go_tile)
                    g_p = torch.matmul(go_tile, v_tile.transpose(-2, -1))
                    g_scores = p * (g_p - delta_tile)
                    g_ip = (2.0 * tau) * ip * g_scores

                    g_psi_q[:, :, q_start:q_end, :] += torch.matmul(g_ip, pk_tile)
                    g_psi_k[:, :, k_start:k_end, :] += torch.matmul(g_ip.transpose(-2, -1), pq_tile)

            g_q = inv_nq * (g_psi_q - (g_psi_q * psi_q).sum(dim=-1, keepdim=True) * psi_q)
            g_k = inv_nk * (g_psi_k - (g_psi_k * psi_k).sum(dim=-1, keepdim=True) * psi_k)

            return (
                g_q.to(dtype=q.dtype),
                g_k.to(dtype=k.dtype),
                g_v.to(dtype=v.dtype),
                None,
                None,
                None,
            )

    def _rmsnorm_fwd_impl(
        x: Any,
        weight: Any,
        eps: float,
        residual: Any | None,
        return_residual: bool,
    ) -> tuple[Any, Any, Any, Any, bool]:
        triton, _ = _import_triton()
        fwd_kernel = _get_triton_kernels()["rmsnorm_fwd"]

        orig_shape = x.shape
        orig_dtype = x.dtype
        device = x.device
        n_cols = int(orig_shape[-1])
        x_2d = x.reshape(-1, n_cols).contiguous()
        n_rows = int(x_2d.shape[0])

        has_residual = residual is not None
        res_2d = (
            residual.to(device=device).reshape(n_rows, n_cols).contiguous()
            if has_residual
            else x_2d
        )
        w_f32 = weight.to(device=device, dtype=torch.float32).contiguous()
        store_dtype = _triton_store_dtype(torch, orig_dtype)
        out_2d = torch.empty((n_rows, n_cols), device=device, dtype=store_dtype)
        rstd = torch.empty((n_rows,), device=device, dtype=torch.float32)

        # Store fused residual sum when needed for return or backward pass
        need_store_res = has_residual and (
            return_residual or x.requires_grad or weight.requires_grad or residual.requires_grad
        )
        res_out_2d = (
            torch.empty((n_rows, n_cols), device=device, dtype=store_dtype)
            if need_store_res
            else x_2d
        )

        max_block_d = 4096
        block_d = min(max_block_d, max(16, triton.next_power_of_2(n_cols)))
        single_block = n_cols <= block_d

        fwd_kernel[(n_rows,)](
            x_2d,
            res_2d,
            w_f32,
            out_2d,
            res_out_2d,
            rstd,
            x_2d.stride(0),
            res_2d.stride(0),
            out_2d.stride(0),
            res_out_2d.stride(0),
            n_cols,
            eps,
            HAS_RESIDUAL=has_residual,
            STORE_RESIDUAL=need_store_res,
            SINGLE_BLOCK=single_block,
            BLOCK_D=block_d,
        )

        out_final = out_2d if store_dtype == orig_dtype else out_2d.to(dtype=orig_dtype)
        if need_store_res:
            h_saved = res_out_2d if store_dtype == orig_dtype else res_out_2d.to(dtype=orig_dtype)
        else:
            h_saved = x_2d
        return out_final, h_saved, w_f32, rstd, has_residual

    def _rmsnorm_bwd_impl(
        h_2d: Any,
        w_f32: Any,
        rstd: Any,
        grad_out: Any | None,
        grad_res_out: Any | None,
        orig_shape: tuple[int, ...],
        orig_dtype: Any,
        weight_dtype: Any,
        has_residual: bool,
        res_dtype: Any,
        need_dx: bool,
        need_dw: bool,
        need_dres: bool,
    ) -> tuple[Any, Any, Any]:
        n_rows, n_cols = h_2d.shape
        device = h_2d.device

        if grad_out is None:
            # Only residual branch received gradient
            dh_2d = (
                grad_res_out.reshape(n_rows, n_cols).contiguous()
                if grad_res_out is not None
                else torch.zeros((n_rows, n_cols), device=device, dtype=orig_dtype)
            )
            grad_x = dh_2d.reshape(orig_shape).to(dtype=orig_dtype) if need_dx else None
            grad_w = torch.zeros((n_cols,), device=device, dtype=weight_dtype) if need_dw else None
            grad_res = (
                dh_2d.reshape(orig_shape).to(dtype=res_dtype)
                if (has_residual and need_dres)
                else None
            )
            return grad_x, grad_w, grad_res

        triton, _ = _import_triton()
        bwd_kernel = _get_triton_kernels()["rmsnorm_bwd"]

        dy_2d = grad_out.reshape(n_rows, n_cols).contiguous()
        has_dh_out = grad_res_out is not None
        dh_out_2d = grad_res_out.reshape(n_rows, n_cols).contiguous() if has_dh_out else dy_2d
        store_dtype = _triton_store_dtype(torch, orig_dtype)
        dx_2d = torch.empty((n_rows, n_cols), device=device, dtype=store_dtype)

        max_block_d = 4096
        block_d = min(max_block_d, max(16, triton.next_power_of_2(n_cols)))
        single_block = n_cols <= block_d
        num_progs = min(n_rows, 128)

        dw_partial = (
            torch.empty((num_progs, n_cols), device=device, dtype=torch.float32)
            if single_block
            else torch.zeros((num_progs, n_cols), device=device, dtype=torch.float32)
        )

        bwd_kernel[(num_progs,)](
            h_2d,
            w_f32,
            dy_2d,
            dh_out_2d,
            rstd,
            dx_2d,
            dw_partial,
            h_2d.stride(0),
            dy_2d.stride(0),
            dh_out_2d.stride(0),
            dx_2d.stride(0),
            n_rows,
            n_cols,
            num_progs,
            HAS_DH_OUT=has_dh_out,
            SINGLE_BLOCK=single_block,
            BLOCK_D=block_d,
        )

        dx_cast = dx_2d if store_dtype == orig_dtype else dx_2d.to(dtype=orig_dtype)
        grad_x = dx_cast.reshape(orig_shape) if need_dx else None
        grad_w = dw_partial.sum(dim=0).to(dtype=weight_dtype) if need_dw else None
        if has_residual and need_dres:
            grad_res = (
                dx_2d.reshape(orig_shape).to(dtype=res_dtype)
                if res_dtype != store_dtype
                else dx_cast.reshape(orig_shape).clone()
            )
        else:
            grad_res = None
        return grad_x, grad_w, grad_res

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, eps: float, residual: Any | None) -> Any:
            orig_shape = x.shape
            orig_dtype = x.dtype
            device = x.device
            n_cols = int(orig_shape[-1])
            n_rows = int(x.numel()) // n_cols

            ctx.orig_shape = orig_shape
            ctx.orig_dtype = orig_dtype
            ctx.weight_dtype = weight.dtype
            ctx.has_residual = residual is not None
            ctx.res_dtype = residual.dtype if residual is not None else orig_dtype
            ctx.eps = eps

            if n_rows == 0:
                ctx.empty = True
                ctx.save_for_backward(weight)
                return torch.empty(orig_shape, device=device, dtype=orig_dtype)

            ctx.empty = False
            out_2d, h_saved, w_f32, rstd, _ = _rmsnorm_fwd_impl(
                x, weight, eps, residual, return_residual=False
            )
            ctx.save_for_backward(h_saved, w_f32, rstd)
            return out_2d.reshape(orig_shape)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any, None, Any]:
            if getattr(ctx, "empty", False):
                (weight,) = ctx.saved_tensors
                grad_x = (
                    torch.empty(ctx.orig_shape, device=grad_out.device, dtype=ctx.orig_dtype)
                    if ctx.needs_input_grad[0]
                    else None
                )
                grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
                grad_res = (
                    torch.empty(ctx.orig_shape, device=grad_out.device, dtype=ctx.res_dtype)
                    if (ctx.has_residual and ctx.needs_input_grad[3])
                    else None
                )
                return grad_x, grad_w, None, grad_res

            h_2d, w_f32, rstd = ctx.saved_tensors
            grad_x, grad_w, grad_res = _rmsnorm_bwd_impl(
                h_2d,
                w_f32,
                rstd,
                grad_out,
                None,
                ctx.orig_shape,
                ctx.orig_dtype,
                ctx.weight_dtype,
                ctx.has_residual,
                ctx.res_dtype,
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
                ctx.needs_input_grad[3],
            )
            return grad_x, grad_w, None, grad_res

    class _TritonRMSNormResidualFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, x: Any, weight: Any, eps: float, residual: Any | None
        ) -> tuple[Any, Any]:
            orig_shape = x.shape
            orig_dtype = x.dtype
            device = x.device
            n_cols = int(orig_shape[-1])
            n_rows = int(x.numel()) // n_cols

            ctx.orig_shape = orig_shape
            ctx.orig_dtype = orig_dtype
            ctx.weight_dtype = weight.dtype
            ctx.has_residual = residual is not None
            ctx.res_dtype = residual.dtype if residual is not None else orig_dtype
            ctx.eps = eps

            if n_rows == 0:
                ctx.empty = True
                ctx.save_for_backward(weight)
                empty_y = torch.empty(orig_shape, device=device, dtype=orig_dtype)
                empty_h = torch.empty(orig_shape, device=device, dtype=orig_dtype)
                return empty_y, empty_h

            ctx.empty = False
            out_2d, h_saved, w_f32, rstd, _ = _rmsnorm_fwd_impl(
                x, weight, eps, residual, return_residual=True
            )
            ctx.save_for_backward(h_saved, w_f32, rstd)
            return out_2d.reshape(orig_shape), h_saved.reshape(orig_shape)

        @staticmethod
        def backward(ctx: Any, grad_out: Any, grad_res_out: Any) -> tuple[Any, Any, None, Any]:
            if getattr(ctx, "empty", False):
                (weight,) = ctx.saved_tensors
                dev = grad_out.device if grad_out is not None else grad_res_out.device
                grad_x = (
                    torch.empty(ctx.orig_shape, device=dev, dtype=ctx.orig_dtype)
                    if ctx.needs_input_grad[0]
                    else None
                )
                grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
                grad_res = (
                    torch.empty(ctx.orig_shape, device=dev, dtype=ctx.res_dtype)
                    if (ctx.has_residual and ctx.needs_input_grad[3])
                    else None
                )
                return grad_x, grad_w, None, grad_res

            h_2d, w_f32, rstd = ctx.saved_tensors
            grad_x, grad_w, grad_res = _rmsnorm_bwd_impl(
                h_2d,
                w_f32,
                rstd,
                grad_out,
                grad_res_out,
                ctx.orig_shape,
                ctx.orig_dtype,
                ctx.weight_dtype,
                ctx.has_residual,
                ctx.res_dtype,
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
                ctx.needs_input_grad[3],
            )
            return grad_x, grad_w, None, grad_res

    class _TritonNF4LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            packed_uint8: Any,
            absmax: Any,
            bias: Any | None,
            out_features: int,
            in_features: int,
            block_size: int,
            quant_type: str,
        ) -> Any:
            triton, _ = _import_triton()
            kernels = _get_triton_kernels()
            fwd_kernel = kernels["nf4_linear_fwd"]

            orig_shape = x.shape
            orig_dtype = x.dtype
            device = x.device
            prefix_shape = orig_shape[:-1]
            x_2d = x.reshape(-1, in_features).contiguous()
            m_rows = int(x_2d.shape[0])

            has_bias = bias is not None
            ctx.orig_shape = orig_shape
            ctx.orig_dtype = orig_dtype
            ctx.has_bias = has_bias
            ctx.bias_dtype = bias.dtype if has_bias else None
            ctx.out_features = out_features
            ctx.in_features = in_features
            ctx.block_size = block_size

            packed_flat = packed_uint8.reshape(-1).contiguous()
            absmax_flat = absmax.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            lut = _get_codebook_lut(torch, quant_type, device)

            if m_rows == 0:
                ctx.empty = True
                ctx.save_for_backward(packed_flat, absmax_flat, lut)
                return torch.empty((*prefix_shape, out_features), device=device, dtype=orig_dtype)

            ctx.empty = False
            bias_f32 = bias.to(device=device, dtype=torch.float32).contiguous() if has_bias else lut
            store_dtype = _triton_store_dtype(torch, orig_dtype)
            y_out = torch.empty((m_rows, out_features), device=device, dtype=store_dtype)

            block_m = 32 if m_rows >= 32 else 16
            block_n = 32 if out_features >= 32 else 16
            block_k = 32 if in_features >= 32 else 16
            grid = (triton.cdiv(m_rows, block_m), triton.cdiv(out_features, block_n))

            fwd_kernel[grid](
                x_2d,
                packed_flat,
                absmax_flat,
                lut,
                bias_f32,
                y_out,
                m_rows,
                out_features,
                in_features,
                x_2d.stride(0),
                x_2d.stride(1),
                y_out.stride(0),
                y_out.stride(1),
                BLOCK_SIZE_Q=block_size,
                HAS_BIAS=has_bias,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
            )

            ctx.save_for_backward(packed_flat, absmax_flat, lut)
            y_res = y_out if store_dtype == orig_dtype else y_out.to(dtype=orig_dtype)
            return y_res.reshape(*prefix_shape, out_features)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            packed_flat, absmax_flat, lut = ctx.saved_tensors
            device = grad_out.device
            out_features = ctx.out_features
            in_features = ctx.in_features

            if getattr(ctx, "empty", False):
                grad_x = (
                    torch.empty(ctx.orig_shape, device=device, dtype=ctx.orig_dtype)
                    if ctx.needs_input_grad[0]
                    else None
                )
                grad_bias = (
                    torch.zeros((out_features,), device=device, dtype=ctx.bias_dtype)
                    if (ctx.has_bias and ctx.needs_input_grad[3])
                    else None
                )
                return grad_x, None, None, grad_bias, None, None, None, None

            dy_2d = grad_out.reshape(-1, out_features).contiguous()
            m_rows = int(dy_2d.shape[0])

            grad_x = None
            if ctx.needs_input_grad[0]:
                triton, _ = _import_triton()
                bwd_kernel = _get_triton_kernels()["nf4_linear_bwd_dx"]
                dx_store_dtype = _triton_store_dtype(torch, ctx.orig_dtype)
                dx_out = torch.empty((m_rows, in_features), device=device, dtype=dx_store_dtype)

                block_m = 32 if m_rows >= 32 else 16
                block_n = 32 if out_features >= 32 else 16
                block_k = 32 if in_features >= 32 else 16
                grid = (triton.cdiv(m_rows, block_m), triton.cdiv(in_features, block_k))

                bwd_kernel[grid](
                    dy_2d,
                    packed_flat,
                    absmax_flat,
                    lut,
                    dx_out,
                    m_rows,
                    out_features,
                    in_features,
                    dy_2d.stride(0),
                    dy_2d.stride(1),
                    dx_out.stride(0),
                    dx_out.stride(1),
                    BLOCK_SIZE_Q=ctx.block_size,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                )
                dx_res = (
                    dx_out if dx_store_dtype == ctx.orig_dtype else dx_out.to(dtype=ctx.orig_dtype)
                )
                grad_x = dx_res.reshape(ctx.orig_shape)

            grad_bias = None
            if ctx.has_bias and ctx.needs_input_grad[3]:
                grad_bias = dy_2d.to(dtype=torch.float32).sum(dim=0).to(dtype=ctx.bias_dtype)

            return grad_x, None, None, grad_bias, None, None, None, None

    class _TritonSwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, gate: Any, up: Any) -> Any:
            orig_shape = gate.shape
            gate_dtype = gate.dtype
            up_dtype = up.dtype
            device = gate.device
            numel = int(gate.numel())

            ctx.orig_shape = orig_shape
            ctx.gate_dtype = gate_dtype
            ctx.up_dtype = up_dtype

            if numel == 0:
                ctx.empty = True
                return torch.empty(orig_shape, device=device, dtype=gate_dtype)

            triton, _ = _import_triton()
            fwd_kernel = _get_triton_kernels()["swiglu_fwd"]

            gate_flat = gate.contiguous().reshape(-1)
            up_flat = up.to(device=device).contiguous().reshape(-1)
            store_dtype = _triton_store_dtype(torch, gate_dtype)
            out_buf = torch.empty((numel,), device=device, dtype=store_dtype)

            block_size = 1024 if numel >= 1024 else max(64, triton.next_power_of_2(numel))
            grid = (triton.cdiv(numel, block_size),)
            fwd_kernel[grid](
                gate_flat,
                up_flat,
                out_buf,
                numel,
                BLOCK_SIZE=block_size,
            )

            ctx.empty = False
            ctx.save_for_backward(gate_flat, up_flat)
            out_res = out_buf if store_dtype == gate_dtype else out_buf.to(dtype=gate_dtype)
            return out_res.reshape(orig_shape)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any]:
            if getattr(ctx, "empty", False):
                device = grad_out.device
                return (
                    torch.empty(ctx.orig_shape, device=device, dtype=ctx.gate_dtype)
                    if ctx.needs_input_grad[0]
                    else None,
                    torch.empty(ctx.orig_shape, device=device, dtype=ctx.up_dtype)
                    if ctx.needs_input_grad[1]
                    else None,
                )

            need_dgate = bool(ctx.needs_input_grad[0])
            need_dup = bool(ctx.needs_input_grad[1])
            if not need_dgate and not need_dup:
                return None, None

            triton, _ = _import_triton()
            bwd_kernel = _get_triton_kernels()["swiglu_bwd"]

            gate_flat, up_flat = ctx.saved_tensors
            numel = int(gate_flat.numel())
            device = gate_flat.device
            dout_flat = grad_out.contiguous().reshape(-1)

            dg_store = _triton_store_dtype(torch, ctx.gate_dtype)
            du_store = _triton_store_dtype(torch, ctx.up_dtype)
            dgate_buf = (
                torch.empty((numel,), device=device, dtype=dg_store) if need_dgate else dout_flat
            )
            dup_buf = (
                torch.empty((numel,), device=device, dtype=du_store) if need_dup else dout_flat
            )

            block_size = 1024 if numel >= 1024 else max(64, triton.next_power_of_2(numel))
            grid = (triton.cdiv(numel, block_size),)
            bwd_kernel[grid](
                dout_flat,
                gate_flat,
                up_flat,
                dgate_buf,
                dup_buf,
                numel,
                COMPUTE_DGATE=need_dgate,
                COMPUTE_DUP=need_dup,
                BLOCK_SIZE=block_size,
            )

            grad_gate = (
                (
                    dgate_buf if dg_store == ctx.gate_dtype else dgate_buf.to(dtype=ctx.gate_dtype)
                ).reshape(ctx.orig_shape)
                if need_dgate
                else None
            )
            grad_up = (
                (dup_buf if du_store == ctx.up_dtype else dup_buf.to(dtype=ctx.up_dtype)).reshape(
                    ctx.orig_shape
                )
                if need_dup
                else None
            )
            return grad_gate, grad_up

    class _BatchedButterflyOrthogonalFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            expert_indices: Any,
            block_size: int,
            num_experts: int,
            inverse: bool,
            *stage_tensors: Any,
        ) -> Any:
            triton, _ = _import_triton()
            fwd_kernel = _get_triton_kernels()["batched_butterfly_fwd"]

            x_was_2d = x.ndim == 2
            n_tokens, top_k = int(expert_indices.shape[0]), int(expert_indices.shape[1])
            dim = int(x.shape[-1])
            orig_dtype = x.dtype
            device = x.device
            n_blocks = dim // block_size
            active_dim = n_blocks * block_size
            n_pairs = active_dim // 2
            depth = len(stage_tensors)
            n_rows = n_tokens * top_k

            ctx.x_was_2d = x_was_2d
            ctx.n_tokens = n_tokens
            ctx.top_k = top_k
            ctx.dim = dim
            ctx.orig_dtype = orig_dtype
            ctx.block_size = block_size
            ctx.num_experts = num_experts
            ctx.inverse = inverse
            ctx.num_stages = depth
            ctx.stage_shapes = tuple(tuple(t.shape) for t in stage_tensors)
            ctx.stage_dtypes = tuple(t.dtype for t in stage_tensors)

            if n_rows == 0 or n_blocks == 0 or depth == 0:
                ctx.empty = True
                if x_was_2d:
                    return x.unsqueeze(1).expand(n_tokens, top_k, dim).clone()
                return x.clone()

            ctx.empty = False
            idx_flat = (
                expert_indices.to(device=device, dtype=torch.int64).reshape(n_rows).contiguous()
            )

            if x_was_2d:
                x_head = x[:, :active_dim].to(dtype=torch.float32).contiguous()
            else:
                x_head = x.reshape(n_rows, dim)[:, :active_dim].to(dtype=torch.float32).contiguous()

            buf_a = x_head
            buf_b = torch.empty((n_rows, active_dim), device=device, dtype=torch.float32)

            block_r = 32 if n_rows >= 32 else max(1, 1 << (n_rows - 1).bit_length())
            block_p = 32 if n_pairs >= 32 else max(1, 1 << (n_pairs - 1).bit_length())
            grid = (triton.cdiv(n_rows, block_r), triton.cdiv(n_pairs, block_p))
            sign = -1.0 if inverse else 1.0

            stage_order = list(range(depth - 1, -1, -1)) if inverse else list(range(depth))
            theta_tables: list[Any] = [None] * depth

            for step, stage_idx in enumerate(stage_order):
                stride = 1 << stage_idx
                theta_tbl = (
                    stage_tensors[stage_idx]
                    .detach()
                    .to(device=device, dtype=torch.float32)
                    .reshape(num_experts, n_pairs)
                    .contiguous()
                )
                theta_tables[stage_idx] = theta_tbl
                x_row_div = top_k if (step == 0 and x_was_2d) else 1
                fwd_kernel[grid](
                    buf_a,
                    buf_b,
                    theta_tbl,
                    idx_flat,
                    n_rows,
                    active_dim,
                    n_pairs,
                    BLOCK_SIZE=block_size,
                    STRIDE=stride,
                    SIGN=sign,
                    X_ROW_DIV=x_row_div,
                    BLOCK_R=block_r,
                    BLOCK_P=block_p,
                )
                if step == 0 and x_was_2d:
                    buf_a = buf_b
                    buf_b = torch.empty((n_rows, active_dim), device=device, dtype=torch.float32)
                else:
                    buf_a, buf_b = buf_b, buf_a

            ctx.save_for_backward(buf_a, idx_flat, *theta_tables)

            head_out = buf_a.reshape(n_tokens, top_k, active_dim).to(dtype=orig_dtype)
            if active_dim < dim:
                if x_was_2d:
                    tail = x[:, active_dim:].unsqueeze(1).expand(n_tokens, top_k, dim - active_dim)
                else:
                    tail = x[:, :, active_dim:]
                return torch.cat((head_out, tail), dim=-1)
            return head_out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            if getattr(ctx, "empty", False):
                if ctx.x_was_2d:
                    gx = grad_out.sum(dim=1).to(dtype=ctx.orig_dtype)
                else:
                    gx = grad_out.to(dtype=ctx.orig_dtype).clone()
                zero_thetas = tuple(
                    torch.zeros(shape, device=grad_out.device, dtype=dtype)
                    for shape, dtype in zip(ctx.stage_shapes, ctx.stage_dtypes, strict=False)
                )
                return (gx, None, None, None, None, *zero_thetas)

            triton, _ = _import_triton()
            bwd_kernel = _get_triton_kernels()["batched_butterfly_bwd"]

            saved = ctx.saved_tensors
            y_cur = saved[0].contiguous().clone()
            idx_flat = saved[1]
            theta_tables = saved[2:]

            n_tokens = ctx.n_tokens
            top_k = ctx.top_k
            dim = ctx.dim
            block_size = ctx.block_size
            num_experts = ctx.num_experts
            inverse = ctx.inverse
            n_blocks = dim // block_size
            active_dim = n_blocks * block_size
            n_pairs = active_dim // 2
            depth = len(theta_tables)
            n_rows = n_tokens * top_k
            device = y_cur.device

            go_nk = grad_out.reshape(n_tokens, top_k, dim)
            gy_cur = (
                go_nk.reshape(n_rows, dim)[:, :active_dim]
                .to(dtype=torch.float32)
                .contiguous()
                .clone()
            )
            x_prev = torch.empty_like(y_cur)
            gx_prev = torch.empty_like(gy_cur)

            block_r = 32 if n_rows >= 32 else max(1, 1 << (n_rows - 1).bit_length())
            block_p = 32 if n_pairs >= 32 else max(1, 1 << (n_pairs - 1).bit_length())
            num_r_blocks = triton.cdiv(n_rows, block_r)
            grid = (num_r_blocks, triton.cdiv(n_pairs, block_p))
            sign = -1.0 if inverse else 1.0

            dtheta_partial = torch.empty(
                (num_r_blocks, num_experts, n_pairs), device=device, dtype=torch.float32
            )

            bwd_order = list(range(depth)) if inverse else list(range(depth - 1, -1, -1))
            grad_thetas: list[Any] = [None] * depth

            for stage_idx in bwd_order:
                stride = 1 << stage_idx
                theta_tbl = theta_tables[stage_idx]
                bwd_kernel[grid](
                    y_cur,
                    gy_cur,
                    theta_tbl,
                    idx_flat,
                    x_prev,
                    gx_prev,
                    dtheta_partial,
                    n_rows,
                    num_experts,
                    active_dim,
                    n_pairs,
                    BLOCK_SIZE=block_size,
                    STRIDE=stride,
                    SIGN=sign,
                    BLOCK_R=block_r,
                    BLOCK_P=block_p,
                )
                dtheta = dtheta_partial.sum(dim=0).reshape(ctx.stage_shapes[stage_idx])
                grad_thetas[stage_idx] = dtheta.to(dtype=ctx.stage_dtypes[stage_idx])
                y_cur, x_prev = x_prev, y_cur
                gy_cur, gx_prev = gx_prev, gy_cur

            gx_head = gy_cur.reshape(n_tokens, top_k, active_dim)
            if active_dim < dim:
                gx_nk = torch.cat(
                    (gx_head, go_nk[:, :, active_dim:].to(dtype=torch.float32)), dim=-1
                )
            else:
                gx_nk = gx_head

            if ctx.x_was_2d:
                grad_x = gx_nk.sum(dim=1).to(dtype=ctx.orig_dtype)
            else:
                grad_x = gx_nk.to(dtype=ctx.orig_dtype)

            return (grad_x, None, None, None, None, *grad_thetas)

    class _ChunkwiseCausalAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            phi_q: Any,
            phi_k: Any,
            v: Any,
            eps: float,
            chunk_size: int,
            normalize: bool,
        ) -> Any:
            triton, _ = _import_triton()
            fwd_kernel = _get_triton_kernels()["chunkwise_causal_fwd"]

            bsz, heads, seq_len, head_dim_k = phi_q.shape
            head_dim_v = int(v.shape[-1])
            out_dtype = phi_q.dtype
            device = phi_q.device
            bh = bsz * heads

            q_3d = phi_q.reshape(bh, seq_len, head_dim_k).contiguous()
            k_3d = phi_k.reshape(bh, seq_len, head_dim_k).contiguous()
            v_3d = v.reshape(bh, seq_len, head_dim_v).contiguous()

            n_chunks = triton.cdiv(seq_len, chunk_size)
            need_grad = bool(phi_q.requires_grad or phi_k.requires_grad or v.requires_grad)

            out_store_dtype = _triton_store_dtype(torch, out_dtype)
            out_3d = torch.empty((bh, seq_len, head_dim_v), device=device, dtype=out_store_dtype)
            den_2d = (
                torch.empty((bh, seq_len), device=device, dtype=torch.float32)
                if normalize
                else torch.empty((1,), device=device, dtype=torch.float32)
            )
            if need_grad:
                s_states = torch.empty(
                    (bh, n_chunks, head_dim_k, head_dim_v), device=device, dtype=torch.float32
                )
                z_states = (
                    torch.empty((bh, n_chunks, head_dim_k), device=device, dtype=torch.float32)
                    if normalize
                    else torch.empty((1,), device=device, dtype=torch.float32)
                )
            else:
                s_states = torch.empty((1,), device=device, dtype=torch.float32)
                z_states = torch.empty((1,), device=device, dtype=torch.float32)

            block_k = max(16, triton.next_power_of_2(head_dim_k))
            block_v = max(16, triton.next_power_of_2(head_dim_v))

            fwd_kernel[(bh,)](
                q_3d,
                k_3d,
                v_3d,
                out_3d,
                den_2d,
                s_states,
                z_states,
                seq_len,
                n_chunks,
                head_dim_k,
                head_dim_v,
                q_3d.stride(0),
                q_3d.stride(1),
                k_3d.stride(0),
                k_3d.stride(1),
                v_3d.stride(0),
                v_3d.stride(1),
                out_3d.stride(0),
                out_3d.stride(1),
                den_2d.stride(0) if normalize else 0,
                s_states.stride(0) if need_grad else 0,
                s_states.stride(1) if need_grad else 0,
                s_states.stride(2) if need_grad else 0,
                z_states.stride(0) if (need_grad and normalize) else 0,
                z_states.stride(1) if (need_grad and normalize) else 0,
                eps,
                NORMALIZE=normalize,
                STORE_STATES=need_grad,
                BLOCK_T=chunk_size,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
            )

            ctx.bsz = bsz
            ctx.heads = heads
            ctx.chunk_size = chunk_size
            ctx.normalize = normalize
            ctx.q_dtype = phi_q.dtype
            ctx.k_dtype = phi_k.dtype
            ctx.v_dtype = v.dtype
            ctx.save_for_backward(q_3d, k_3d, v_3d, out_3d, den_2d, s_states, z_states)
            out_res = out_3d if out_store_dtype == out_dtype else out_3d.to(dtype=out_dtype)
            return out_res.reshape(bsz, heads, seq_len, head_dim_v)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            triton, _ = _import_triton()
            bwd_kernel = _get_triton_kernels()["chunkwise_causal_bwd"]

            q_3d, k_3d, v_3d, out_3d, den_2d, s_states, z_states = ctx.saved_tensors
            bh, seq_len, head_dim_k = q_3d.shape
            head_dim_v = int(v_3d.shape[-1])
            device = q_3d.device
            chunk_size = ctx.chunk_size
            normalize = ctx.normalize
            n_chunks = triton.cdiv(seq_len, chunk_size)

            do_3d = grad_out.reshape(bh, seq_len, head_dim_v).contiguous()
            dq_store = _triton_store_dtype(torch, ctx.q_dtype)
            dk_store = _triton_store_dtype(torch, ctx.k_dtype)
            dv_store = _triton_store_dtype(torch, ctx.v_dtype)
            dq_3d = torch.empty((bh, seq_len, head_dim_k), device=device, dtype=dq_store)
            dk_3d = torch.empty((bh, seq_len, head_dim_k), device=device, dtype=dk_store)
            dv_3d = torch.empty((bh, seq_len, head_dim_v), device=device, dtype=dv_store)

            block_k = max(16, triton.next_power_of_2(head_dim_k))
            block_v = max(16, triton.next_power_of_2(head_dim_v))

            bwd_kernel[(bh,)](
                q_3d,
                k_3d,
                v_3d,
                out_3d,
                den_2d,
                do_3d,
                s_states,
                z_states,
                dq_3d,
                dk_3d,
                dv_3d,
                seq_len,
                n_chunks,
                head_dim_k,
                head_dim_v,
                q_3d.stride(0),
                q_3d.stride(1),
                k_3d.stride(0),
                k_3d.stride(1),
                v_3d.stride(0),
                v_3d.stride(1),
                out_3d.stride(0),
                out_3d.stride(1),
                den_2d.stride(0) if normalize else 0,
                do_3d.stride(0),
                do_3d.stride(1),
                s_states.stride(0),
                s_states.stride(1),
                s_states.stride(2),
                z_states.stride(0) if normalize else 0,
                z_states.stride(1) if normalize else 0,
                dq_3d.stride(0),
                dq_3d.stride(1),
                dk_3d.stride(0),
                dk_3d.stride(1),
                dv_3d.stride(0),
                dv_3d.stride(1),
                NORMALIZE=normalize,
                BLOCK_T=chunk_size,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
            )

            bsz, heads = ctx.bsz, ctx.heads
            grad_q = (
                (dq_3d if dq_store == ctx.q_dtype else dq_3d.to(dtype=ctx.q_dtype)).reshape(
                    bsz, heads, seq_len, head_dim_k
                )
                if ctx.needs_input_grad[0]
                else None
            )
            grad_k = (
                (dk_3d if dk_store == ctx.k_dtype else dk_3d.to(dtype=ctx.k_dtype)).reshape(
                    bsz, heads, seq_len, head_dim_k
                )
                if ctx.needs_input_grad[1]
                else None
            )
            grad_v = (
                (dv_3d if dv_store == ctx.v_dtype else dv_3d.to(dtype=ctx.v_dtype)).reshape(
                    bsz, heads, seq_len, head_dim_v
                )
                if ctx.needs_input_grad[2]
                else None
            )
            return grad_q, grad_k, grad_v, None, None, None

    _AUTOGRAD_FUNCS = {
        "butterfly": _ButterflyOrthogonalFn,
        "batched_butterfly": _BatchedButterflyOrthogonalFn,
        "ssm": _UnitarySSMScanFn,
        "born_attn": _BornFidelityAttnFn,
        "chunkwise_causal": _ChunkwiseCausalAttnFn,
        "nf4_linear": _TritonNF4LinearFn,
        "rmsnorm": _TritonRMSNormFn,
        "rmsnorm_residual": _TritonRMSNormResidualFn,
        "swiglu": _TritonSwiGLUFn,
    }
    return _AUTOGRAD_FUNCS


def _normalize_butterfly_stage_angles(
    torch: Any,
    stage_angles: Any,
    n_blocks: int,
    block_size: int,
) -> tuple[Any, ...]:
    half_block = block_size // 2
    n_pairs = n_blocks * half_block
    if isinstance(stage_angles, torch.Tensor):
        if stage_angles.ndim != 3:
            raise ValidationError(
                "Stacked stage_angles must have shape (depth, num_blocks, block_size // 2); "
                f"got {tuple(stage_angles.shape)}."
            )
        depth = int(stage_angles.shape[0])
        if int(stage_angles.shape[1]) != n_blocks or int(stage_angles.shape[2]) != half_block:
            raise ValidationError(
                f"Stacked stage_angles shape mismatch: expected (depth, {n_blocks}, {half_block}); "
                f"got {tuple(stage_angles.shape)}."
            )
        return tuple(stage_angles[k] for k in range(depth))

    if isinstance(stage_angles, (Sequence, torch.nn.ParameterList)):
        tensors = tuple(stage_angles)
        for stage_idx, theta in enumerate(tensors):
            if not isinstance(theta, torch.Tensor):
                raise ValidationError(
                    f"stage_angles[{stage_idx}] must be a torch.Tensor; got {type(theta).__name__}."
                )
            if int(theta.numel()) != n_pairs:
                raise ValidationError(
                    f"stage_angles[{stage_idx}] must have {n_pairs} elements "
                    f"(num_blocks={n_blocks}, block_size={block_size}); "
                    f"got shape {tuple(theta.shape)}."
                )
        return tensors

    raise ValidationError(
        "stage_angles must be a Tensor of shape (depth, num_blocks, block_size // 2) "
        f"or a Sequence[Tensor]; got {type(stage_angles).__name__}."
    )


def _butterfly_orthogonal_torch_fallback(
    torch: Any,
    x: Any,
    stage_tensors: tuple[Any, ...],
    block_size: int,
    *,
    inverse: bool,
) -> Any:
    dim = int(x.shape[-1])
    n_blocks = dim // block_size
    if n_blocks == 0 or not stage_tensors:
        return x

    active_dim = n_blocks * block_size
    prefix_shape = x.shape[:-1]
    orig_dtype = x.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    head = x[..., :active_dim].to(dtype=compute_dtype).reshape(*prefix_shape, n_blocks, block_size)
    tail = x[..., active_dim:] if active_dim < dim else None

    stages = list(enumerate(stage_tensors))
    if inverse:
        stages.reverse()

    for stage_idx, theta in stages:
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        ang = theta.to(device=head.device, dtype=compute_dtype).reshape(n_blocks, groups, stride)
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

    head = head.reshape(*prefix_shape, active_dim).to(dtype=orig_dtype)
    if tail is not None:
        return torch.cat((head, tail), dim=-1)
    return head


def triton_butterfly_orthogonal_apply(
    x: Any,
    stage_angles: Any,
    block_size: int,
    *,
    inverse: bool = False,
) -> Any:
    """Apply a butterfly ``SO(d)`` Givens-rotation circuit along the last dimension of ``x``.

    Matches the exact pairing convention of ``ButterflyOFTLinear``:
    - Each stage ``k`` pairs elements separated by ``stride = 2**k`` within blocks of
      size ``block_size``.
    - Tail elements beyond ``(d // block_size) * block_size`` are preserved unchanged.
    - Accepts ``stage_angles`` either as a ``Sequence[Tensor]`` of shape
      ``(num_blocks, groups, stride)`` or as a stacked tensor of shape
      ``(depth, num_blocks, block_size // 2)``.
    """
    torch = _import_torch()
    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValidationError("x must be a torch.Tensor with at least 1 dimension.")
    if not isinstance(inverse, bool):
        raise ValidationError(f"inverse must be a bool; got {type(inverse).__name__}.")

    b_size = _validate_positive_int(block_size, "block_size", minimum=1)
    dim = int(x.shape[-1])
    if b_size == 1 or dim < b_size:
        return x
    if b_size & (b_size - 1) != 0:
        raise ValidationError(f"block_size must be a power of 2 >= 2; got {b_size}.")

    n_blocks = dim // b_size
    stage_tensors = _normalize_butterfly_stage_angles(torch, stage_angles, n_blocks, b_size)
    if not stage_tensors:
        return x
    max_depth = int(round(math.log2(b_size)))
    if len(stage_tensors) > max_depth:
        raise ValidationError(
            f"Number of stages ({len(stage_tensors)}) exceeds log2(block_size) ({max_depth})."
        )

    if _should_use_triton(x):
        fn = _get_autograd_funcs()["butterfly"]
        return fn.apply(x, b_size, inverse, *stage_tensors)

    return _butterfly_orthogonal_torch_fallback(torch, x, stage_tensors, b_size, inverse=inverse)


def _unitary_ssm_scan_torch_fallback(
    torch: Any,
    u_real: Any,
    u_imag: Any | None,
    lam_real: Any,
    lam_imag: Any,
    h0_real: Any | None,
    h0_imag: Any | None,
) -> tuple[Any, Any]:
    bsz, seq_len, d_state = u_real.shape
    device = u_real.device
    out_dtype = u_real.dtype
    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    u_re_f = u_real.to(dtype=compute_dtype)
    u_im_f = (
        torch.zeros_like(u_re_f)
        if u_imag is None
        else u_imag.to(device=device, dtype=compute_dtype)
    )
    lam_re_f = lam_real.to(device=device, dtype=compute_dtype)
    lam_im_f = lam_imag.to(device=device, dtype=compute_dtype)

    h_re = (
        torch.zeros((bsz, d_state), device=device, dtype=compute_dtype)
        if h0_real is None
        else h0_real.to(device=device, dtype=compute_dtype)
    )
    h_im = (
        torch.zeros((bsz, d_state), device=device, dtype=compute_dtype)
        if h0_imag is None
        else h0_imag.to(device=device, dtype=compute_dtype)
    )

    out_re: list[Any] = []
    out_im: list[Any] = []
    for t in range(seq_len):
        next_re = lam_re_f * h_re - lam_im_f * h_im + u_re_f[:, t, :]
        next_im = lam_re_f * h_im + lam_im_f * h_re + u_im_f[:, t, :]
        h_re, h_im = next_re, next_im
        out_re.append(h_re)
        out_im.append(h_im)

    return (
        torch.stack(out_re, dim=1).to(dtype=out_dtype),
        torch.stack(out_im, dim=1).to(dtype=out_dtype),
    )


def triton_unitary_ssm_scan(
    u_real: Any,
    u_imag: Any | None,
    lam_real: Any,
    lam_imag: Any,
    h0_real: Any | None = None,
    h0_imag: Any | None = None,
) -> tuple[Any, Any]:
    """Compute the complex diagonal recurrence ``h_t = lambda * h_{t-1} + u_t``.

    Args:
        u_real: Real input sequence of shape ``(B, T, D)``.
        u_imag: Optional imaginary input sequence of shape ``(B, T, D)`` (defaults to 0).
        lam_real: Real part of diagonal state transition ``lambda`` of shape ``(D,)``.
        lam_imag: Imaginary part of diagonal state transition ``lambda`` of shape ``(D,)``.
        h0_real: Optional real initial state of shape ``(B, D)``.
        h0_imag: Optional imaginary initial state of shape ``(B, D)``.

    Returns:
        Tuple ``(h_real, h_imag)`` of shape ``(B, T, D)`` matching ``u_real.dtype``.
    """
    torch = _import_torch()
    if not isinstance(u_real, torch.Tensor) or u_real.ndim != 3:
        raise ValidationError("u_real must be a 3D torch.Tensor of shape (B, T, D).")
    bsz, seq_len, d_state = u_real.shape

    if u_imag is not None and (
        not isinstance(u_imag, torch.Tensor) or tuple(u_imag.shape) != (bsz, seq_len, d_state)
    ):
        raise ValidationError(
            f"u_imag must match u_real shape {(bsz, seq_len, d_state)}; "
            f"got {getattr(u_imag, 'shape', type(u_imag).__name__)}."
        )
    if not isinstance(lam_real, torch.Tensor) or tuple(lam_real.shape) != (d_state,):
        raise ValidationError(
            f"lam_real must have shape ({d_state},); got "
            f"{getattr(lam_real, 'shape', type(lam_real).__name__)}."
        )
    if not isinstance(lam_imag, torch.Tensor) or tuple(lam_imag.shape) != (d_state,):
        raise ValidationError(
            f"lam_imag must have shape ({d_state},); got "
            f"{getattr(lam_imag, 'shape', type(lam_imag).__name__)}."
        )
    if h0_real is not None and (
        not isinstance(h0_real, torch.Tensor) or tuple(h0_real.shape) != (bsz, d_state)
    ):
        raise ValidationError(
            f"h0_real must have shape {(bsz, d_state)}; got "
            f"{getattr(h0_real, 'shape', type(h0_real).__name__)}."
        )
    if h0_imag is not None and (
        not isinstance(h0_imag, torch.Tensor) or tuple(h0_imag.shape) != (bsz, d_state)
    ):
        raise ValidationError(
            f"h0_imag must have shape {(bsz, d_state)}; got "
            f"{getattr(h0_imag, 'shape', type(h0_imag).__name__)}."
        )

    if seq_len == 0 or bsz == 0 or d_state == 0:
        empty_re = u_real.new_empty((bsz, seq_len, d_state))
        empty_im = u_real.new_empty((bsz, seq_len, d_state))
        return empty_re, empty_im

    if _should_use_triton(u_real):
        fn = _get_autograd_funcs()["ssm"]
        return fn.apply(u_real, u_imag, lam_real, lam_imag, h0_real, h0_imag)

    return _unitary_ssm_scan_torch_fallback(
        torch, u_real, u_imag, lam_real, lam_imag, h0_real, h0_imag
    )


def _born_fidelity_attn_torch_fallback(
    torch: Any,
    q: Any,
    k: Any,
    v: Any,
    *,
    tau: float,
    causal: bool,
    eps: float,
) -> Any:
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_f = q.to(dtype=compute_dtype)
    k_f = k.to(dtype=compute_dtype)
    v_f = v.to(dtype=compute_dtype)

    psi_q = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + eps)
    psi_k = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + eps)

    ip = torch.matmul(psi_q, psi_k.transpose(-2, -1))
    scores = tau * (ip * ip)

    if causal:
        seq_q = int(q.shape[2])
        seq_k = int(k.shape[2])
        q_idx = torch.arange(seq_q, device=q.device).unsqueeze(-1)
        k_idx = torch.arange(seq_k, device=q.device).unsqueeze(0)
        mask = k_idx <= q_idx
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -float("inf"))

    attn = torch.softmax(scores, dim=-1)
    if causal:
        attn = torch.nan_to_num(attn, nan=0.0)
    out = torch.matmul(attn, v_f)
    return out.to(dtype=q.dtype)


def triton_born_fidelity_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    tau: float = 1.0,
    causal: bool = False,
    eps: float = 1e-8,
) -> Any:
    """Compute Flash-style tiled Born-rule quantum fidelity attention.

    Evaluates ``A_ij = softmax_j(tau * |<psi_i | psi_j>|^2)`` where
    ``psi_i = q_i / sqrt(||q_i||_2^2 + eps)`` and
    ``psi_j = k_j / sqrt(||k_j||_2^2 + eps)`` in SRAM tiles without materializing
    the ``T_q x T_k`` attention matrix in global memory.

    Args:
        q: Query tensor of shape ``(B, H, T_q, D)``.
        k: Key tensor of shape ``(B, H, T_k, D)``.
        v: Value tensor of shape ``(B, H, T_k, D)``.
        tau: Inverse-temperature scale factor for Born-rule fidelity scores.
        causal: If ``True``, masks out keys with index ``j > i``.
        eps: Positive numerical stability constant for L2 normalization.

    Returns:
        Attention output tensor of shape ``(B, H, T_q, D)`` matching ``q.dtype``.
    """
    torch = _import_torch()
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        raise ValidationError("q must be a 4D torch.Tensor of shape (B, H, T_q, D).")
    if not isinstance(k, torch.Tensor) or k.ndim != 4:
        raise ValidationError("k must be a 4D torch.Tensor of shape (B, H, T_k, D).")
    if not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValidationError("v must be a 4D torch.Tensor of shape (B, H, T_k, D).")

    bsz, heads, seq_q, head_dim = q.shape
    if k.shape[0] != bsz or k.shape[1] != heads or k.shape[3] != head_dim:
        raise ValidationError(
            f"k shape {tuple(k.shape)} is incompatible with q shape {tuple(q.shape)}."
        )
    if v.shape != k.shape:
        raise ValidationError(f"v shape {tuple(v.shape)} must match k shape {tuple(k.shape)}.")

    tau_val = _validate_finite_float(tau, "tau")
    eps_val = _validate_finite_float(eps, "eps", strictly_positive=True)
    if not isinstance(causal, bool):
        raise ValidationError(f"causal must be a bool; got {type(causal).__name__}.")

    seq_k = int(k.shape[2])
    if seq_q == 0 or seq_k == 0 or bsz == 0 or heads == 0:
        return torch.zeros((bsz, heads, seq_q, head_dim), device=q.device, dtype=q.dtype)

    if _should_use_triton(q):
        fn = _get_autograd_funcs()["born_attn"]
        return fn.apply(q, k, v, tau_val, causal, eps_val)

    return _born_fidelity_attn_torch_fallback(
        torch, q, k, v, tau=tau_val, causal=causal, eps=eps_val
    )


def _nf4_dequantize_torch_fallback(
    torch: Any,
    packed_uint8: Any,
    absmax: Any,
    shape: tuple[int, ...],
    numel: int,
    block_size: int,
    quant_type: str,
    out_dtype: Any,
) -> Any:
    device = packed_uint8.device
    flat_bytes = packed_uint8.reshape(-1)
    high = ((flat_bytes >> 4) & 0x0F).long()
    low = (flat_bytes & 0x0F).long()
    codes = torch.stack((high, low), dim=-1).reshape(-1)[:numel]

    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    lut = _get_codebook_lut(torch, quant_type, device).to(dtype=compute_dtype)
    vals = lut[codes]

    n_blocks = (numel + block_size - 1) // block_size
    scales = absmax.to(device=device, dtype=compute_dtype).reshape(n_blocks)
    blk_idx = torch.arange(numel, device=device, dtype=torch.long) // block_size
    dequant = vals * scales[blk_idx]
    return dequant.reshape(shape).to(dtype=out_dtype)


def triton_nf4_dequantize(
    packed_uint8: Any,
    absmax: Any,
    orig_shape: Sequence[int],
    *,
    block_size: int = 64,
    quant_type: str = "nf4",
    dtype: Any = None,
) -> Any:
    """Fused blockwise 4-bit NormalFloat (NF4) or symmetric INT4 dequantization.

    Unpacks nibble-packed ``uint8`` weights (high nibble = even element, low nibble
    = odd element, matching ``ecosystem_advanced.quantize_nf4_blockwise``), maps
    4-bit codes through the 16-level codebook, multiplies by blockwise ``absmax``
    scales, and writes directly to the output tensor in a single coalesced pass.

    Args:
        packed_uint8: Nibble-packed ``torch.uint8`` tensor of length ``ceil(numel / 2)``.
        absmax: Blockwise scale tensor of length ``ceil(numel / block_size)``.
        orig_shape: Target output shape.
        block_size: Number of contiguous elements sharing each ``absmax`` scale.
        quant_type: Quantization codebook type, either ``"nf4"`` or ``"int4"``.
        dtype: Optional output ``torch.dtype`` (defaults to ``torch.float32``).

    Returns:
        Dequantized floating-point tensor of shape ``tuple(orig_shape)``.
    """
    torch = _import_torch()
    if not isinstance(packed_uint8, torch.Tensor):
        raise ValidationError(
            f"packed_uint8 must be a torch.Tensor; got {type(packed_uint8).__name__}."
        )
    if packed_uint8.dtype != torch.uint8:
        raise ValidationError(
            f"packed_uint8 must have dtype torch.uint8; got {packed_uint8.dtype}."
        )
    if not isinstance(absmax, torch.Tensor):
        raise ValidationError(f"absmax must be a torch.Tensor; got {type(absmax).__name__}.")
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)
    if quant_type not in ("nf4", "int4"):
        raise ValidationError(f"quant_type must be 'nf4' or 'int4'; got {quant_type!r}.")

    shape = tuple(_validate_positive_int(int(s), "orig_shape entry", minimum=0) for s in orig_shape)
    numel = int(math.prod(shape)) if shape else 1
    out_dtype = torch.float32 if dtype is None else dtype
    device = packed_uint8.device
    if numel == 0:
        return torch.empty(shape, device=device, dtype=out_dtype)

    n_bytes = (numel + 1) // 2
    if int(packed_uint8.numel()) != n_bytes:
        raise ValidationError(
            f"packed_uint8 has {int(packed_uint8.numel())} bytes; expected {n_bytes} "
            f"for {numel} elements."
        )
    n_blocks = (numel + bsize - 1) // bsize
    if int(absmax.numel()) != n_blocks:
        raise ValidationError(
            f"absmax has {int(absmax.numel())} blocks; expected {n_blocks} for shape {shape} "
            f"with block_size={bsize}."
        )

    if _should_use_triton(packed_uint8):
        triton, _ = _import_triton()
        kernel = _get_triton_kernels()["nf4_dequant"]
        packed_flat = packed_uint8.reshape(-1).contiguous()
        absmax_flat = absmax.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
        lut = _get_codebook_lut(torch, quant_type, device)
        store_dtype = _triton_store_dtype(torch, out_dtype)
        out_flat = torch.empty((numel,), device=device, dtype=store_dtype)

        block_bytes = 256 if n_bytes >= 256 else max(16, triton.next_power_of_2(n_bytes))
        grid = (triton.cdiv(n_bytes, block_bytes),)
        kernel[grid](
            packed_flat,
            absmax_flat,
            lut,
            out_flat,
            numel,
            n_bytes,
            BLOCK_SIZE_Q=bsize,
            EVEN_Q_BLOCK=(bsize % 2 == 0),
            BLOCK_BYTES=block_bytes,
        )
        out_res = out_flat if store_dtype == out_dtype else out_flat.to(dtype=out_dtype)
        return out_res.reshape(shape)

    return _nf4_dequantize_torch_fallback(
        torch, packed_uint8, absmax, shape, numel, bsize, quant_type, out_dtype
    )


def _rmsnorm_torch_fallback(
    torch: Any,
    x: Any,
    weight: Any,
    eps: float,
    *,
    residual: Any | None = None,
    return_residual: bool = False,
) -> Any:
    orig_dtype = x.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    w_f = weight.to(device=x.device, dtype=compute_dtype)
    h_f = x.to(dtype=compute_dtype)
    if residual is not None:
        h_f = h_f + residual.to(device=x.device, dtype=compute_dtype)
    if x.numel() == 0:
        y = (h_f * w_f).to(dtype=orig_dtype)
        if return_residual:
            return y, h_f.to(dtype=orig_dtype)
        return y
    rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (h_f * rstd * w_f).to(dtype=orig_dtype)
    if return_residual:
        return y, h_f.to(dtype=orig_dtype)
    return y


def triton_rmsnorm(
    x: Any,
    weight: Any,
    eps: float = 1e-6,
    *,
    residual: Any | None = None,
    return_residual: bool = False,
) -> Any:
    """Apply fused Root Mean Square Layer Normalization with optional residual addition.

    Matches the ``_RMSNorm`` convention in ``openqml.qml.ecosystem_sequence``:
    when ``residual`` is provided, fuses ``h = x + residual`` in ``float32``
    registers before computing ``rstd = rsqrt(mean(h^2) + eps)`` and
    ``y = (h * rstd * weight).to(x.dtype)`` in a single pass with fused analytical
    backward for ``x``, ``weight``, and ``residual``.

    Args:
        x: Input tensor of shape ``(*batch, D)`` with ``D >= 1``.
        weight: Scale parameter tensor of shape ``(D,)``.
        eps: Positive numerical stability constant.
        residual: Optional residual tensor matching ``x.shape`` fused in-register.
        return_residual: If ``True``, returns ``(y, h)`` where ``h = x + residual``
            (or ``x`` when ``residual is None``) in ``x.dtype``.

    Returns:
        Normalized tensor ``y`` (or tuple ``(y, h)`` when ``return_residual=True``)
        of shape ``x.shape`` and dtype ``x.dtype``.
    """
    torch = _import_torch()
    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValidationError("x must be a torch.Tensor with at least 1 dimension.")
    dim = int(x.shape[-1])
    if dim < 1:
        raise ValidationError(f"Last dimension of x must be >= 1; got {dim}.")
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (dim,):
        raise ValidationError(
            f"weight must be a 1D torch.Tensor of shape ({dim},); "
            f"got {getattr(weight, 'shape', type(weight).__name__)}."
        )
    if residual is not None:
        if not isinstance(residual, torch.Tensor) or residual.shape != x.shape:
            raise ValidationError(
                f"residual must be a torch.Tensor matching x.shape {tuple(x.shape)}; "
                f"got {getattr(residual, 'shape', type(residual).__name__)}."
            )
    if not isinstance(return_residual, bool):
        raise ValidationError(
            f"return_residual must be a bool; got {type(return_residual).__name__}."
        )
    eps_val = _validate_finite_float(eps, "eps", strictly_positive=True)

    if (
        getattr(x, "is_meta", False)
        or getattr(weight, "is_meta", False)
        or (residual is not None and getattr(residual, "is_meta", False))
    ):
        empty_y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        if return_residual:
            return empty_y, torch.empty(x.shape, device=x.device, dtype=x.dtype)
        return empty_y

    if _should_use_triton(x):
        funcs = _get_autograd_funcs()
        if return_residual:
            return funcs["rmsnorm_residual"].apply(x, weight, eps_val, residual)
        return funcs["rmsnorm"].apply(x, weight, eps_val, residual)

    return _rmsnorm_torch_fallback(
        torch, x, weight, eps_val, residual=residual, return_residual=return_residual
    )


def _nf4_linear_torch_fallback(
    torch: Any,
    x: Any,
    packed_uint8: Any,
    absmax: Any,
    out_features: int,
    in_features: int,
    block_size: int,
    quant_type: str,
    bias: Any | None,
) -> Any:
    orig_dtype = x.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    numel = out_features * in_features
    w_comp = _nf4_dequantize_torch_fallback(
        torch,
        packed_uint8,
        absmax,
        (out_features, in_features),
        numel,
        block_size,
        quant_type,
        compute_dtype,
    )
    bias_comp = None if bias is None else bias.to(device=x.device, dtype=compute_dtype)
    y_comp = torch.nn.functional.linear(x.to(dtype=compute_dtype), w_comp, bias_comp)
    return y_comp.to(dtype=orig_dtype)


def triton_nf4_linear(
    x: Any,
    packed_uint8: Any,
    absmax: Any,
    out_features: int,
    in_features: int,
    *,
    block_size: int = 64,
    quant_type: str = "nf4",
    bias: Any = None,
) -> Any:
    """Fused 4-bit weight-only dequantize-in-SRAM linear projection ``Y = X @ dequant(W)^T + bias``.

    Unpacks nibble-packed ``uint8`` NF4 or symmetric INT4 weights and applies
    blockwise ``absmax`` scales inside Triton SRAM/register tiles during the GEMM,
    avoiding materialization of the full ``(out_features, in_features)`` weight
    matrix in HBM. Supports exact autograd backward for ``x`` and ``bias``.

    Args:
        x: Input tensor of shape ``(*batch, in_features)``.
        packed_uint8: Nibble-packed ``torch.uint8`` tensor of length ``ceil(out_features *
        in_features / 2)``.
        absmax: Blockwise scale tensor of length ``ceil(out_features * in_features / block_size)``.
        out_features: Number of output features.
        in_features: Number of input features (must match ``x.shape[-1]``).
        block_size: Number of contiguous weight elements sharing each ``absmax`` scale.
        quant_type: Quantization codebook type, either ``"nf4"`` or ``"int4"``.
        bias: Optional 1D bias tensor of shape ``(out_features,)``.

    Returns:
        Output tensor of shape ``(*batch, out_features)`` matching ``x.dtype``.
    """
    torch = _import_torch()
    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValidationError("x must be a torch.Tensor with at least 1 dimension.")
    if not isinstance(packed_uint8, torch.Tensor):
        raise ValidationError(
            f"packed_uint8 must be a torch.Tensor; got {type(packed_uint8).__name__}."
        )
    if packed_uint8.dtype != torch.uint8:
        raise ValidationError(
            f"packed_uint8 must have dtype torch.uint8; got {packed_uint8.dtype}."
        )
    if not isinstance(absmax, torch.Tensor):
        raise ValidationError(f"absmax must be a torch.Tensor; got {type(absmax).__name__}.")

    n_out = _validate_positive_int(out_features, "out_features", minimum=1)
    k_in = _validate_positive_int(in_features, "in_features", minimum=1)
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)
    if quant_type not in ("nf4", "int4"):
        raise ValidationError(f"quant_type must be 'nf4' or 'int4'; got {quant_type!r}.")
    if int(x.shape[-1]) != k_in:
        raise ValidationError(
            f"Last dimension of x ({int(x.shape[-1])}) must match in_features ({k_in})."
        )
    if bias is not None and (not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (n_out,)):
        raise ValidationError(
            f"bias must be a 1D torch.Tensor of shape ({n_out},); "
            f"got {getattr(bias, 'shape', type(bias).__name__)}."
        )

    numel = n_out * k_in
    n_bytes = (numel + 1) // 2
    if int(packed_uint8.numel()) != n_bytes:
        raise ValidationError(
            f"packed_uint8 has {int(packed_uint8.numel())} bytes; expected {n_bytes} "
            f"for shape ({n_out}, {k_in})."
        )
    n_blocks = (numel + bsize - 1) // bsize
    if int(absmax.numel()) != n_blocks:
        raise ValidationError(
            f"absmax has {int(absmax.numel())} blocks; expected {n_blocks} "
            f"for shape ({n_out}, {k_in}) with block_size={bsize}."
        )

    if (
        getattr(x, "is_meta", False)
        or getattr(packed_uint8, "is_meta", False)
        or getattr(absmax, "is_meta", False)
        or (bias is not None and getattr(bias, "is_meta", False))
    ):
        return torch.empty((*x.shape[:-1], n_out), device=x.device, dtype=x.dtype)

    if _should_use_triton(x):
        fn = _get_autograd_funcs()["nf4_linear"]
        return fn.apply(x, packed_uint8, absmax, bias, n_out, k_in, bsize, quant_type)

    return _nf4_linear_torch_fallback(
        torch, x, packed_uint8, absmax, n_out, k_in, bsize, quant_type, bias
    )


def _swiglu_torch_fallback(torch: Any, gate: Any, up: Any) -> Any:
    orig_dtype = gate.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    g_f = gate.to(dtype=compute_dtype)
    u_f = up.to(device=gate.device, dtype=compute_dtype)
    return (torch.nn.functional.silu(g_f) * u_f).to(dtype=orig_dtype)


def triton_swiglu(gate: Any, up: Any) -> Any:
    """Apply fused SwiGLU activation ``silu(gate) * up`` with single-pass backward.

    Computes ``gate * sigmoid(gate) * up`` in ``float32`` registers and evaluates
    both ``dgate`` and ``dup`` analytically in one backward pass without storing
    ``silu(gate)``.

    Args:
        gate: Gate tensor of arbitrary shape.
        up: Up-projection tensor matching ``gate.shape``.

    Returns:
        Activated tensor of shape ``gate.shape`` and dtype ``gate.dtype``.
    """
    torch = _import_torch()
    if not isinstance(gate, torch.Tensor):
        raise ValidationError(f"gate must be a torch.Tensor; got {type(gate).__name__}.")
    if not isinstance(up, torch.Tensor):
        raise ValidationError(f"up must be a torch.Tensor; got {type(up).__name__}.")
    if gate.shape != up.shape:
        raise ValidationError(
            f"gate shape {tuple(gate.shape)} must match up shape {tuple(up.shape)}."
        )

    if getattr(gate, "is_meta", False) or getattr(up, "is_meta", False):
        return torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)

    if _should_use_triton(gate):
        fn = _get_autograd_funcs()["swiglu"]
        return fn.apply(gate, up)

    return _swiglu_torch_fallback(torch, gate, up)


def _normalize_batched_butterfly_angles(
    torch: Any,
    expert_angles: Any,
    n_blocks: int,
    block_size: int,
) -> tuple[tuple[Any, ...], int]:
    half_block = block_size // 2
    n_pairs = n_blocks * half_block

    if isinstance(expert_angles, torch.Tensor):
        if expert_angles.ndim != 4:
            raise ValidationError(
                "Stacked expert_angles must have shape (depth, num_experts, num_blocks, "
                "block_size // 2); "
                f"got {tuple(expert_angles.shape)}."
            )
        depth = int(expert_angles.shape[0])
        num_experts = int(expert_angles.shape[1])
        if num_experts < 1:
            raise ValidationError(f"num_experts must be >= 1; got {num_experts}.")
        if int(expert_angles.shape[2]) != n_blocks or int(expert_angles.shape[3]) != half_block:
            raise ValidationError(
                f"Stacked expert_angles shape mismatch: expected (depth, E, {n_blocks}, "
                f"{half_block}); "
                f"got {tuple(expert_angles.shape)}."
            )
        return tuple(expert_angles[k] for k in range(depth)), num_experts

    if isinstance(expert_angles, (Sequence, torch.nn.ParameterList)):
        tensors = tuple(expert_angles)
        if not tensors:
            return (), 0
        num_experts: int | None = None
        for stage_idx, theta in enumerate(tensors):
            if not isinstance(theta, torch.Tensor) or theta.ndim < 2:
                raise ValidationError(
                    f"expert_angles[{stage_idx}] must be a torch.Tensor with ndim >= 2; "
                    f"got {type(theta).__name__}."
                )
            cur_e = int(theta.shape[0])
            if cur_e < 1:
                raise ValidationError(f"num_experts must be >= 1; got {cur_e}.")
            if num_experts is None:
                num_experts = cur_e
            elif cur_e != num_experts:
                raise ValidationError(
                    f"expert_angles[{stage_idx}] has {cur_e} experts; expected {num_experts}."
                )
            if int(theta.numel()) != num_experts * n_pairs:
                raise ValidationError(
                    f"expert_angles[{stage_idx}] must have {num_experts * n_pairs} elements "
                    f"(num_experts={num_experts}, num_blocks={n_blocks}, block_size={block_size}); "
                    f"got shape {tuple(theta.shape)}."
                )
        return tensors, int(num_experts or 0)

    raise ValidationError(
        "expert_angles must be a Sequence[Tensor] of shape (E, num_blocks, groups, stride) "
        f"or a 4D Tensor (depth, E, num_blocks, block_size // 2); got "
        f"{type(expert_angles).__name__}."
    )


def _batched_butterfly_torch_fallback(
    torch: Any,
    x: Any,
    stage_tensors: tuple[Any, ...],
    expert_indices: Any,
    block_size: int,
    num_experts: int,
    *,
    inverse: bool,
) -> Any:
    n_tokens, top_k = int(expert_indices.shape[0]), int(expert_indices.shape[1])
    dim = int(x.shape[-1])
    n_blocks = dim // block_size
    x_nk = x.unsqueeze(1).expand(n_tokens, top_k, dim) if x.ndim == 2 else x

    if n_tokens == 0 or top_k == 0 or n_blocks == 0 or not stage_tensors:
        return x_nk.clone()

    active_dim = n_blocks * block_size
    orig_dtype = x.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    device = x.device
    idx_long = expert_indices.to(device=device, dtype=torch.long)

    head = (
        x_nk[..., :active_dim]
        .to(dtype=compute_dtype)
        .reshape(n_tokens, top_k, n_blocks, block_size)
    )
    tail = x_nk[..., active_dim:] if active_dim < dim else None

    stages = list(enumerate(stage_tensors))
    if inverse:
        stages.reverse()

    for stage_idx, theta in stages:
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        ang_table = theta.to(device=device, dtype=compute_dtype).reshape(
            num_experts, n_blocks, groups, stride
        )
        ang = ang_table[idx_long]
        if inverse:
            ang = -ang
        c = torch.cos(ang)
        s = torch.sin(ang)
        view = head.reshape(n_tokens, top_k, n_blocks, groups, 2, stride)
        x0 = view[..., 0, :]
        x1 = view[..., 1, :]
        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1
        head = torch.stack((y0, y1), dim=-2).reshape(n_tokens, top_k, n_blocks, block_size)

    head = head.reshape(n_tokens, top_k, active_dim).to(dtype=orig_dtype)
    if tail is not None:
        return torch.cat((head, tail.to(dtype=orig_dtype)), dim=-1)
    return head


def triton_batched_butterfly_apply(
    x: Any,
    expert_angles: Any,
    expert_indices: Any,
    block_size: int,
    *,
    inverse: bool = False,
    validate_indices: bool = True,
) -> Any:
    """Apply per-token routed Butterfly ``SO(d)`` Givens rotations from an expert angle table.

    Reads per-expert Givens angles directly from the ``(E, n_pairs)`` table inside
    the Triton kernel without materializing gathered ``(N, K, n_pairs)`` angle
    tensors in global memory. Includes exact analytical backward for both ``x``
    and ``expert_angles``.

    Args:
        x: Input tensor of shape ``(N, D)`` or ``(N, K, D)``.
        expert_angles: Sequence of ``depth`` tensors each of shape
            ``(E, num_blocks, groups, stride)`` (or stacked 4D tensor
            ``(depth, E, num_blocks, block_size // 2)``).
        expert_indices: Integer routing table of shape ``(N, K)`` with entries in ``[0, E - 1]``.
        block_size: Power-of-2 butterfly block size (tail dimensions beyond
            ``(D // block_size) * block_size`` are preserved unchanged).
        inverse: If ``True``, apply the exact transpose/inverse rotation.

    Returns:
        Rotated tensor of shape ``(N, K, D)`` matching ``x.dtype``.
    """
    torch = _import_torch()
    if not isinstance(x, torch.Tensor) or x.ndim not in (2, 3):
        raise ValidationError(
            f"x must be a 2D (N, D) or 3D (N, K, D) torch.Tensor; got "
            f"{getattr(x, 'shape', type(x).__name__)}."
        )
    if not isinstance(expert_indices, torch.Tensor) or expert_indices.ndim != 2:
        raise ValidationError("expert_indices must be a 2D integer torch.Tensor of shape (N, K).")
    if expert_indices.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValidationError(
            f"expert_indices must have an integer dtype; got {expert_indices.dtype}."
        )
    if not isinstance(inverse, bool):
        raise ValidationError(f"inverse must be a bool; got {type(inverse).__name__}.")

    n_tokens, top_k = int(expert_indices.shape[0]), int(expert_indices.shape[1])
    dim = int(x.shape[-1])
    if int(x.shape[0]) != n_tokens:
        raise ValidationError(
            f"x batch size ({int(x.shape[0])}) must match expert_indices rows ({n_tokens})."
        )
    if x.ndim == 3 and int(x.shape[1]) != top_k:
        raise ValidationError(
            f"x slot dimension ({int(x.shape[1])}) must match expert_indices cols ({top_k})."
        )

    b_size = _validate_positive_int(block_size, "block_size", minimum=1)
    if b_size == 1 or dim < b_size:
        if x.ndim == 2:
            return x.unsqueeze(1).expand(n_tokens, top_k, dim).clone()
        return x.clone()
    if b_size & (b_size - 1) != 0:
        raise ValidationError(f"block_size must be a power of 2 >= 2; got {b_size}.")

    n_blocks = dim // b_size
    stage_tensors, num_experts = _normalize_batched_butterfly_angles(
        torch, expert_angles, n_blocks, b_size
    )
    if not stage_tensors:
        if x.ndim == 2:
            return x.unsqueeze(1).expand(n_tokens, top_k, dim).clone()
        return x.clone()
    max_depth = int(round(math.log2(b_size)))
    if len(stage_tensors) > max_depth:
        raise ValidationError(
            f"Number of stages ({len(stage_tensors)}) exceeds log2(block_size) ({max_depth})."
        )

    if (
        getattr(x, "is_meta", False)
        or getattr(expert_indices, "is_meta", False)
        or any(getattr(t, "is_meta", False) for t in stage_tensors)
    ):
        return torch.empty((n_tokens, top_k, dim), device=x.device, dtype=x.dtype)

    if validate_indices and n_tokens > 0 and top_k > 0:
        if expert_indices.is_cuda:
            torch._assert_async(
                ((expert_indices >= 0) & (expert_indices < num_experts)).all(),
                f"expert_indices values must be in [0, {num_experts - 1}].",
            )
        else:
            min_idx = int(expert_indices.min().item())
            max_idx = int(expert_indices.max().item())
            if min_idx < 0 or max_idx >= num_experts:
                raise ValidationError(
                    f"expert_indices values must be in [0, {num_experts - 1}]; "
                    f"got range [{min_idx}, {max_idx}]."
                )

    if _should_use_triton(x):
        fn = _get_autograd_funcs()["batched_butterfly"]
        return fn.apply(x, expert_indices, b_size, num_experts, inverse, *stage_tensors)

    return _batched_butterfly_torch_fallback(
        torch, x, stage_tensors, expert_indices, b_size, num_experts, inverse=inverse
    )


def _apply_causal_linear_feature_map(
    torch: Any,
    z: Any,
    *,
    feature_map: str,
    scale: float,
    eps: float,
) -> Any:
    compute_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    z_f = z.to(dtype=compute_dtype)
    if scale != 1.0:
        z_f = z_f * scale
    if feature_map == "born":
        amps = torch.nn.functional.elu(z_f) + 1.0
        probs = amps * amps
        return probs / (probs.sum(dim=-1, keepdim=True) + eps)
    if feature_map == "elu":
        return torch.nn.functional.elu(z_f) + 1.0
    return z_f


def _chunkwise_causal_attn_torch_fallback(
    torch: Any,
    phi_q: Any,
    phi_k: Any,
    v: Any,
    *,
    eps: float,
    chunk_size: int,
    normalize: bool,
) -> Any:
    bsz, heads, seq_len, _ = phi_q.shape
    compute_dtype = torch.float64 if phi_q.dtype == torch.float64 else torch.float32
    v_f = v.to(device=phi_q.device, dtype=compute_dtype)
    q_f = phi_q.to(dtype=compute_dtype)
    k_f = phi_k.to(dtype=compute_dtype)

    if seq_len <= chunk_size:
        scores = torch.matmul(q_f, k_f.transpose(-1, -2)).tril()
        num = torch.matmul(scores, v_f)
        if normalize:
            den = scores.sum(dim=-1, keepdim=True) + eps
            return num / den
        return num

    q_chunks = q_f.split(chunk_size, dim=2)
    k_chunks = k_f.split(chunk_size, dim=2)
    v_chunks = v_f.split(chunk_size, dim=2)
    num_chunks = len(q_chunks)

    running_kv = None
    running_k = None
    outputs: list[Any] = []
    for idx in range(num_chunks):
        q_c = q_chunks[idx]
        k_c = k_chunks[idx]
        v_c = v_chunks[idx]
        scores = torch.matmul(q_c, k_c.transpose(-1, -2)).tril()
        num = torch.matmul(scores, v_c)
        if running_kv is not None:
            num = num + torch.matmul(q_c, running_kv)
        if normalize:
            den = scores.sum(dim=-1, keepdim=True)
            if running_k is not None:
                den = den + torch.matmul(q_c, running_k.unsqueeze(-1))
            outputs.append(num / (den + eps))
        else:
            outputs.append(num)
        if idx + 1 < num_chunks:
            delta_kv = torch.matmul(k_c.transpose(-1, -2), v_c)
            running_kv = delta_kv if running_kv is None else running_kv + delta_kv
            if normalize:
                delta_k = k_c.sum(dim=-2)
                running_k = delta_k if running_k is None else running_k + delta_k
    return torch.cat(outputs, dim=2)


def triton_chunkwise_causal_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    feature_map: str = "born",
    scale: float | None = None,
    eps: float = 1e-6,
    chunk_size: int = 32,
    normalize: bool = True,
) -> Any:
    """Compute FlashLinearAttention-style chunkwise causal linear / Born-rule attention.

    Tiles causal positive-feature linear attention into ``chunk_size`` SRAM chunks
    combining intra-chunk causal dot products with inter-chunk running KV-state
    ``S = sum_{j < c} phi(k_j)^T v_j`` accumulation without materializing 5D
    ``(B, H, T, d_k, d_v)`` state tensors or ``(B, H, T, T)`` attention matrices
    in HBM. Includes a fused reverse-mode chunkwise Triton backward pass and an
    exact PyTorch chunkwise fallback.

    Args:
        q: Query tensor of shape ``(B, H, T, D_k)``.
        k: Key tensor of shape ``(B, H, T, D_k)``.
        v: Value tensor of shape ``(B, H, T, D_v)``.
        feature_map: Positive feature map applied to ``q`` and ``k``:
            - ``"born"``: Born-rule squared-amplitude simplex map
              ``(elu(z) + 1)^2 / (sum((elu(z) + 1)^2) + eps)`` matching
              ``TorchQuantumNystromAttention._forward_causal``.
            - ``"elu"``: Positive linear-attention map ``elu(z) + 1``.
            - ``"none"`` or ``"identity"``: Use pre-mapped ``q`` and ``k`` directly.
        scale: Optional pre-feature scaling factor (defaults to ``1 / sqrt(D_k)`` for
            ``"born"`` and ``"elu"``, and ``1.0`` for ``"none"``/``"identity"``).
        eps: Positive numerical stability constant.
        chunk_size: Power-of-2 chunk tile size ``BLOCK_T >= 16`` (default ``32``).
        normalize: If ``True``, divide by the causal feature denominator plus ``eps``.

    Returns:
        Attention output tensor of shape ``(B, H, T, D_v)`` matching ``q.dtype``.
    """
    torch = _import_torch()
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        raise ValidationError("q must be a 4D torch.Tensor of shape (B, H, T, D_k).")
    if not isinstance(k, torch.Tensor) or k.ndim != 4:
        raise ValidationError("k must be a 4D torch.Tensor of shape (B, H, T, D_k).")
    if not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValidationError("v must be a 4D torch.Tensor of shape (B, H, T, D_v).")

    bsz, heads, seq_len, head_dim_k = q.shape
    if tuple(k.shape) != (bsz, heads, seq_len, head_dim_k):
        raise ValidationError(f"k shape {tuple(k.shape)} must match q shape {tuple(q.shape)}.")
    if v.shape[0] != bsz or v.shape[1] != heads or v.shape[2] != seq_len:
        raise ValidationError(
            f"v leading dimensions {tuple(v.shape[:3])} must match q {tuple(q.shape[:3])}."
        )
    head_dim_v = int(v.shape[3])
    if head_dim_k < 1 or head_dim_v < 1:
        raise ValidationError(
            f"Head dimensions must be >= 1; got D_k={head_dim_k}, D_v={head_dim_v}."
        )

    if feature_map not in ("born", "elu", "none", "identity"):
        raise ValidationError(
            f"feature_map must be 'born', 'elu', 'none', or 'identity'; got {feature_map!r}."
        )
    eps_val = _validate_finite_float(eps, "eps", strictly_positive=True)
    c_size = _validate_positive_int(chunk_size, "chunk_size", minimum=16)
    if c_size & (c_size - 1) != 0:
        raise ValidationError(f"chunk_size must be a power of 2 >= 16; got {c_size}.")
    if not isinstance(normalize, bool):
        raise ValidationError(f"normalize must be a bool; got {type(normalize).__name__}.")

    if scale is None:
        scale_val = (
            1.0 if feature_map in ("none", "identity") else 1.0 / math.sqrt(float(head_dim_k))
        )
    else:
        scale_val = _validate_finite_float(scale, "scale")

    orig_dtype = q.dtype
    if getattr(q, "is_meta", False) or getattr(k, "is_meta", False) or getattr(v, "is_meta", False):
        return torch.empty((bsz, heads, seq_len, head_dim_v), device=q.device, dtype=orig_dtype)

    if seq_len == 0 or bsz == 0 or heads == 0:
        return torch.empty((bsz, heads, seq_len, head_dim_v), device=q.device, dtype=orig_dtype)

    phi_q = _apply_causal_linear_feature_map(
        torch, q, feature_map=feature_map, scale=scale_val, eps=eps_val
    )
    phi_k = _apply_causal_linear_feature_map(
        torch, k, feature_map=feature_map, scale=scale_val, eps=eps_val
    )

    if _should_use_triton(q) and head_dim_k <= 128 and head_dim_v <= 128 and c_size <= 128:
        fn = _get_autograd_funcs()["chunkwise_causal"]
        out_f32 = fn.apply(phi_q, phi_k, v, eps_val, c_size, normalize)
        return out_f32.to(dtype=orig_dtype)

    out_f32 = _chunkwise_causal_attn_torch_fallback(
        torch, phi_q, phi_k, v, eps=eps_val, chunk_size=c_size, normalize=normalize
    )
    return out_f32.to(dtype=orig_dtype)
