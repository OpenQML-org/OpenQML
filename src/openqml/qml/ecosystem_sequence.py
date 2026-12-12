"""PyTorch long-sequence and linear-attention modules for OpenQML.

Provides native ``torch.nn.Module`` sequence mixers and composable hybrid Transformer
blocks grounded in unitary spectral dynamics, landmark Nyström kernel factorization,
and tensor-network feed-forward compression:

- ``TorchUnitarySpectralSSM``: Diagonal damped-unitary state-space model with strictly
  bounded spectrum ``|lambda_k| < 1``, exact ``O(T log T)`` parallel FFT convolution,
  and exact ``O(1)``-per-token autoregressive recurrent stepping.
- ``TorchQuantumNystromAttention``: Multi-head linear-complexity attention using
  adaptive landmark Nyström factorization for bidirectional sequences and a positive
  Born-rule feature map with exact causal prefix-sum recurrence for autoregressive tasks.
- ``HybridQuantumTransformerBlock``: Pre-RMSNorm residual block pairing either sequence
  mixer with an MPO-compressed SwiGLU feed-forward network (via ``MPOLinear``) or a
  standard dense SwiGLU feed-forward network.

PyTorch is imported lazily via module-level ``__getattr__`` so importing this module
never eagerly loads ``torch``.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Any, Literal

from ..errors import ValidationError

__all__ = [
    "HybridQuantumTransformerBlock",
    "TorchQuantumNystromAttention",
    "TorchUnitarySpectralSSM",
]

_CLASS_CACHE: dict[str, type] = {}


def _import_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for openqml.qml.ecosystem_sequence. "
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


_AUTOCAST_DEVICE_TYPES = frozenset({"cpu", "cuda", "xpu", "mps", "hpu", "privateuseone"})


def _target_output_dtype(torch: Any, x: Any) -> Any:
    dev_type = x.device.type
    if dev_type in _AUTOCAST_DEVICE_TYPES and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _autocast_disabled(torch: Any, device_type: str) -> Any:
    if device_type in _AUTOCAST_DEVICE_TYPES:
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


def _work_dtypes(torch: Any, dtype: Any) -> tuple[Any, Any]:
    if dtype == torch.float64:
        return torch.float64, torch.complex128
    return torch.float32, torch.complex64


def _build_rmsnorm_cls() -> type:
    torch, nn, _ = _import_torch()

    class _RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization computed in float32 for AMP stability."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.dim = _validate_positive_int(dim, "dim")
            self.eps = _validate_real(eps, "eps", strictly_positive=True)
            self.weight = nn.Parameter(torch.ones(self.dim))

        def forward(self, x: Any) -> Any:
            out_dtype = _target_output_dtype(torch, x)
            if (
                not getattr(x, "is_meta", False)
                and out_dtype != torch.float64
                and not getattr(torch.compiler, "is_compiling", lambda: False)()
                and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            ):
                from ._triton_hybrid import _should_use_triton, triton_rmsnorm

                if _should_use_triton(x):
                    return triton_rmsnorm(x.to(dtype=out_dtype), self.weight, eps=self.eps)
            work_dtype, _ = _work_dtypes(torch, out_dtype)
            with _autocast_disabled(torch, x.device.type):
                x_f = x.to(dtype=work_dtype)
                inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                normed = x_f * inv_rms
                out = normed * self.weight.to(dtype=work_dtype)
            return out.to(dtype=out_dtype)

        def extra_repr(self) -> str:
            return f"dim={self.dim}, eps={self.eps}"

    _RMSNorm.__name__ = "_RMSNorm"
    _RMSNorm.__qualname__ = "_RMSNorm"
    return _RMSNorm


def _build_unitary_spectral_ssm_cls() -> type:
    torch, nn, F = _import_torch()

    class TorchUnitarySpectralSSM(nn.Module):
        """Damped unitary diagonal State-Space Model with O(T log T) FFT and O(1) stepping.

        Evolves a complex diagonal state ``h_t in C^{d_state}`` under:

        .. math::
            h_t = \\lambda \\odot h_{t-1} + \\Delta \\odot (W_B x_t), \\quad
            \\lambda_k = \\exp(\\Delta_k (-\\gamma_k + i \\omega_k))

        with ``gamma_k = softplus(raw_gamma_k) + damping_floor > 0`` and
        ``Delta_k >= dt_min > 0``, guaranteeing ``|lambda_k| < 1`` identically.
        """

        def __init__(
            self,
            d_model: int,
            d_state: int = 64,
            *,
            damping_floor: float = 1e-3,
            dt_min: float = 1e-3,
            dt_max: float = 0.1,
            bidirectional: bool = False,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = _validate_positive_int(d_model, "d_model")
            self.d_state = _validate_positive_int(d_state, "d_state")
            self.damping_floor = _validate_real(
                damping_floor, "damping_floor", strictly_positive=True
            )
            self.dt_min = _validate_real(dt_min, "dt_min", strictly_positive=True)
            self.dt_max = _validate_real(dt_max, "dt_max", strictly_positive=True)
            if self.dt_min > self.dt_max:
                raise ValidationError(
                    f"dt_min ({self.dt_min}) must be <= dt_max ({self.dt_max})."
                )
            if not isinstance(bidirectional, bool):
                raise ValidationError(
                    f"bidirectional must be a bool; got {type(bidirectional).__name__}."
                )
            self.bidirectional = bidirectional
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p
            self._log_dt_min = math.log(self.dt_min)
            self._log_dt_max = math.log(self.dt_max)

            self.in_proj = nn.Linear(self.d_model, self.d_state, bias=False)
            self.d_skip = nn.Parameter(torch.ones(self.d_model))
            self.dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

            self.log_dt = nn.Parameter(
                torch.linspace(self._log_dt_min, self._log_dt_max, self.d_state)
            )
            self.raw_gamma = nn.Parameter(torch.full((self.d_state,), -1.0))
            self.omega = nn.Parameter(torch.linspace(0.1, math.pi, self.d_state))

            scale_c = 1.0 / math.sqrt(float(self.d_state))
            self.c_re = nn.Parameter(torch.randn(self.d_model, self.d_state) * scale_c)
            self.c_im = nn.Parameter(torch.randn(self.d_model, self.d_state) * scale_c)

            if self.bidirectional:
                self.log_dt_bwd = nn.Parameter(
                    torch.linspace(self._log_dt_min, self._log_dt_max, self.d_state)
                )
                self.raw_gamma_bwd = nn.Parameter(torch.full((self.d_state,), -1.0))
                self.omega_bwd = nn.Parameter(torch.linspace(0.1, math.pi, self.d_state))
                self.c_re_bwd = nn.Parameter(torch.randn(self.d_model, self.d_state) * scale_c)
                self.c_im_bwd = nn.Parameter(torch.randn(self.d_model, self.d_state) * scale_c)
            self.register_buffer("_steps_cache", torch.empty(0), persistent=False)

        def _dynamics_params(
            self, *, backward: bool = False, dtype: Any = None
        ) -> tuple[Any, Any, Any]:
            target_dtype = torch.float32 if dtype is None else dtype
            if backward:
                log_dt = self.log_dt_bwd.to(dtype=target_dtype)
                raw_gamma = self.raw_gamma_bwd.to(dtype=target_dtype)
                omega = self.omega_bwd.to(dtype=target_dtype)
            else:
                log_dt = self.log_dt.to(dtype=target_dtype)
                raw_gamma = self.raw_gamma.to(dtype=target_dtype)
                omega = self.omega.to(dtype=target_dtype)
            dt = torch.exp(log_dt.clamp(min=self._log_dt_min, max=self._log_dt_max))
            gamma = F.softplus(raw_gamma) + self.damping_floor
            return dt, gamma, omega

        def spectral_radius(self) -> float:
            """Return max_k |lambda_k| strictly less than 1.0."""
            with torch.no_grad():
                dt, gamma, _ = self._dynamics_params(backward=False, dtype=torch.float64)
                radius = float(torch.exp(-dt * gamma).max().item())
                if self.bidirectional:
                    dt_b, gamma_b, _ = self._dynamics_params(backward=True, dtype=torch.float64)
                    radius_b = float(torch.exp(-dt_b * gamma_b).max().item())
                    radius = max(radius, radius_b)
            if radius >= 1.0:
                radius = math.nextafter(1.0, 0.0)
            return radius

        def init_state(
            self,
            batch_size: int,
            device: Any = None,
            dtype: Any = None,
        ) -> Any:
            """Allocate a zero complex recurrent state of shape ``(batch_size, d_state)``."""
            if self.bidirectional:
                raise ValidationError(
                    "init_state() is only supported when bidirectional=False."
                )
            bsz = _validate_positive_int(batch_size, "batch_size", minimum=0)
            dev = self.log_dt.device if device is None else device
            if dtype is None:
                _, state_dtype = _work_dtypes(torch, self.log_dt.dtype)
            else:
                if not getattr(dtype, "is_complex", False):
                    raise ValidationError(
                        f"state dtype must be a complex torch.dtype; got {dtype!r}."
                    )
                state_dtype = dtype
            return torch.zeros((bsz, self.d_state), device=dev, dtype=state_dtype)

        def _get_steps(self, seq_len: int, device: Any, dtype: Any) -> Any:
            cache = self._steps_cache
            if cache.numel() >= seq_len and cache.device == device and cache.dtype == dtype:
                return cache[:seq_len]
            if getattr(torch.compiler, "is_compiling", lambda: False)():
                return torch.arange(seq_len, device=device, dtype=dtype)
            new_cache = torch.arange(max(seq_len, 256), device=device, dtype=dtype)
            self._steps_cache = new_cache
            return new_cache[:seq_len]

        def _fft_causal_scan(
            self,
            u: Any,
            dt: Any,
            gamma: Any,
            omega: Any,
            state: Any = None,
        ) -> tuple[Any, Any]:
            """Exact O(T log T) causal convolution via contiguous last-dim rfft/irfft."""
            seq_len = u.shape[1]
            device = u.device
            work_dtype = u.dtype
            log_lam = torch.complex(-dt * gamma, dt * omega)

            if seq_len == 1:
                h_re = u * dt.unsqueeze(0).unsqueeze(0)
                h_im = torch.zeros_like(h_re)
                if state is not None:
                    lam = torch.exp(log_lam)
                    s_c = state.to(device=device, dtype=lam.dtype) * lam.unsqueeze(0)
                    h_re = h_re + s_c.real.unsqueeze(1)
                    h_im = h_im + s_c.imag.unsqueeze(1)
                return h_re, h_im

            steps = self._get_steps(seq_len, device, work_dtype)
            k_c = torch.exp(log_lam.unsqueeze(-1) * steps.unsqueeze(0))
            k_scaled = k_c * dt.unsqueeze(-1)
            k_pair = torch.stack((k_scaled.real, k_scaled.imag), dim=0)

            n_fft = max(2, 1 << (2 * seq_len - 1).bit_length())
            u_t = u.transpose(1, 2).contiguous()
            u_f = torch.fft.rfft(u_t, n=n_fft, dim=-1)
            k_f = torch.fft.rfft(k_pair, n=n_fft, dim=-1)
            h_pair = torch.fft.irfft(
                u_f.unsqueeze(0) * k_f.unsqueeze(1), n=n_fft, dim=-1
            )[..., :seq_len]
            h_re = h_pair[0]
            h_im = h_pair[1]

            if state is not None:
                pow1 = k_c * k_c[:, 1:2]
                s_c = state.to(device=device, dtype=k_c.dtype).unsqueeze(-1)
                s_contrib = pow1.unsqueeze(0) * s_c
                h_re = h_re + s_contrib.real
                h_im = h_im + s_contrib.imag

            return h_re.transpose(1, 2), h_im.transpose(1, 2)

        def forward(
            self,
            x: Any,
            state: Any = None,
            return_state: bool = False,
        ) -> Any:
            """Process sequence ``x`` of shape ``(B, T, d_model)`` via O(T log T) FFT."""
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValidationError(
                    f"Expected x of shape (B, T, {self.d_model}); got {tuple(x.shape)}."
                )
            bsz, seq_len, _ = x.shape
            if self.bidirectional and (state is not None or return_state):
                raise ValidationError(
                    "state and return_state=True are only supported when bidirectional=False."
                )
            if state is not None:
                if not isinstance(state, torch.Tensor) or not state.is_complex():
                    raise ValidationError(
                        "state must be a complex torch.Tensor of shape (B, d_state)."
                    )
                if state.ndim != 2 or tuple(state.shape) != (bsz, self.d_state):
                    raise ValidationError(
                        f"Expected state of shape ({bsz}, {self.d_state}); got {tuple(state.shape)}."
                    )

            out_dtype = _target_output_dtype(torch, x)
            work_dtype, state_dtype = _work_dtypes(torch, out_dtype)
            if seq_len == 0:
                empty = x.new_empty((bsz, 0, self.d_model), dtype=out_dtype)
                if return_state:
                    final = (
                        state
                        if state is not None
                        else self.init_state(bsz, device=x.device, dtype=state_dtype)
                    )
                    return empty, final
                return empty

            u_raw = self.in_proj(x)
            with _autocast_disabled(torch, x.device.type):
                x_f = x.to(dtype=work_dtype)
                u = u_raw.to(dtype=work_dtype)

                dt, gamma, omega = self._dynamics_params(backward=False, dtype=work_dtype)
                h_re, h_im = self._fft_causal_scan(u, dt, gamma, omega, state=state)
                y_f = (
                    F.linear(h_re, self.c_re.to(dtype=work_dtype))
                    - F.linear(h_im, self.c_im.to(dtype=work_dtype))
                )

                if self.bidirectional:
                    dt_b, gamma_b, omega_b = self._dynamics_params(backward=True, dtype=work_dtype)
                    u_rev = torch.flip(u, dims=(1,))
                    hb_re, hb_im = self._fft_causal_scan(
                        u_rev, dt_b, gamma_b, omega_b, state=None
                    )
                    yb_rev = F.linear(hb_re, self.c_re_bwd.to(dtype=work_dtype)) - F.linear(
                        hb_im, self.c_im_bwd.to(dtype=work_dtype)
                    )
                    y_f = y_f + torch.flip(yb_rev, dims=(1,))
                    final_state = None
                else:
                    final_state = torch.complex(h_re[:, -1, :], h_im[:, -1, :])

                y_f = y_f + x_f * self.d_skip.to(dtype=work_dtype)

            y = self.dropout(y_f.to(dtype=out_dtype))
            if return_state:
                return y, final_state
            return y

        def step(self, x_t: Any, state: Any = None) -> tuple[Any, Any]:
            """Exact O(1)-per-token autoregressive update for ``x_t`` of shape ``(B, d_model)``."""
            if self.bidirectional:
                raise ValidationError(
                    "step() is only supported when bidirectional=False."
                )
            if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
                raise ValidationError(
                    f"Expected x_t of shape (B, {self.d_model}); got {tuple(x_t.shape)}."
                )
            bsz = x_t.shape[0]
            if state is not None:
                if not isinstance(state, torch.Tensor) or not state.is_complex():
                    raise ValidationError(
                        "state must be a complex torch.Tensor of shape (B, d_state)."
                    )
                if state.ndim != 2 or tuple(state.shape) != (bsz, self.d_state):
                    raise ValidationError(
                        f"Expected state of shape ({bsz}, {self.d_state}); got {tuple(state.shape)}."
                    )

            out_dtype = _target_output_dtype(torch, x_t)
            work_dtype, _ = _work_dtypes(torch, out_dtype)
            u_raw = self.in_proj(x_t)
            with _autocast_disabled(torch, x_t.device.type):
                x_f = x_t.to(dtype=work_dtype)
                u_t = u_raw.to(dtype=work_dtype)
                dt, gamma, omega = self._dynamics_params(backward=False, dtype=work_dtype)

                lam_mag = torch.exp(-dt * gamma)
                lam_ang = dt * omega
                lam_re = lam_mag * torch.cos(lam_ang)
                lam_im = lam_mag * torch.sin(lam_ang)

                if state is None:
                    h_re = u_t * dt
                    h_im = torch.zeros_like(h_re)
                else:
                    s_re = state.real.to(device=x_t.device, dtype=work_dtype)
                    s_im = state.imag.to(device=x_t.device, dtype=work_dtype)
                    h_re = lam_re * s_re - lam_im * s_im + u_t * dt
                    h_im = lam_re * s_im + lam_im * s_re

                y_f = (
                    F.linear(h_re, self.c_re.to(dtype=work_dtype))
                    - F.linear(h_im, self.c_im.to(dtype=work_dtype))
                    + x_f * self.d_skip.to(dtype=work_dtype)
                )
                next_state = torch.complex(h_re, h_im)

            y_t = self.dropout(y_f.to(dtype=out_dtype))
            return y_t, next_state

        def extra_repr(self) -> str:
            return (
                f"d_model={self.d_model}, d_state={self.d_state}, "
                f"damping_floor={self.damping_floor}, bidirectional={self.bidirectional}, "
                f"dropout={self.dropout_p}"
            )

    TorchUnitarySpectralSSM.__name__ = "TorchUnitarySpectralSSM"
    TorchUnitarySpectralSSM.__qualname__ = "TorchUnitarySpectralSSM"
    return TorchUnitarySpectralSSM


def _build_quantum_nystrom_attention_cls() -> type:
    torch, nn, F = _import_torch()

    def _born_positive_features(z: Any, eps: float) -> Any:
        """Strictly positive Born-rule squared-amplitude feature map on the simplex."""
        amps = F.elu(z) + 1.0
        probs = amps * amps
        return probs / (probs.sum(dim=-1, keepdim=True) + eps)

    class TorchQuantumNystromAttention(nn.Module):
        """Multi-head O(T * m) Nyström spectral and causal Born-rule linear attention.

        - Bidirectional (``causal=False``): Adaptive pooled landmark Nyström
          factorization with Tikhonov-regularized pseudoinverse in float32, avoiding
          any ``T x T`` attention matrix allocation.
        - Causal (``causal=True``): Positive-definite Born-rule squared-amplitude
          feature map with exact chunkwise-parallel dual-form GEMM recurrence,
          enforcing zero future-token leakage with no ``T x T`` allocation.
        """

        def __init__(
            self,
            d_model: int,
            num_heads: int = 8,
            *,
            num_landmarks: int = 32,
            causal: bool = False,
            dropout: float = 0.0,
            eps: float = 1e-6,
            bias: bool = True,
        ) -> None:
            super().__init__()
            self.d_model = _validate_positive_int(d_model, "d_model")
            self.num_heads = _validate_positive_int(num_heads, "num_heads")
            if self.d_model % self.num_heads != 0:
                raise ValidationError(
                    f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})."
                )
            self.head_dim = self.d_model // self.num_heads
            self.num_landmarks = _validate_positive_int(num_landmarks, "num_landmarks", minimum=1)
            if not isinstance(causal, bool):
                raise ValidationError(f"causal must be a bool; got {type(causal).__name__}.")
            self.causal = causal
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p
            self.eps = _validate_real(eps, "eps", strictly_positive=True)
            if not isinstance(bias, bool):
                raise ValidationError(f"bias must be a bool; got {type(bias).__name__}.")
            self.use_bias = bias
            self._causal_chunk_size = 64

            self.q_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
            self.k_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
            self.v_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
            self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
            self.attn_dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

        def _pool_landmarks(self, tensor: Any, m: int) -> Any:
            """Pool ``(B, H, T, d_k)`` into ``(B, H, m, d_k)`` landmarks."""
            bsz, heads, seq_len, head_dim = tensor.shape
            if m >= seq_len:
                return tensor
            reshaped = tensor.reshape(bsz * heads, seq_len, head_dim).transpose(1, 2)
            pooled = F.adaptive_avg_pool1d(reshaped, m).transpose(1, 2)
            return pooled.reshape(bsz, heads, m, head_dim)

        def _forward_bidirectional(self, q: Any, k: Any, v: Any) -> Any:
            seq_len = q.shape[2]
            m = min(self.num_landmarks, seq_len)
            scale = 1.0 / math.sqrt(float(self.head_dim))

            q_land = self._pool_landmarks(q, m)
            k_land = self._pool_landmarks(k, m)

            s_qm = torch.softmax(torch.matmul(q, k_land.transpose(-2, -1)) * scale, dim=-1)
            s_mm = torch.softmax(torch.matmul(q_land, k_land.transpose(-2, -1)) * scale, dim=-1)
            s_mk = torch.softmax(torch.matmul(q_land, k.transpose(-2, -1)) * scale, dim=-1)

            s_mm_t = s_mm.transpose(-2, -1)
            gram = torch.matmul(s_mm_t, s_mm)
            eye = torch.eye(m, device=q.device, dtype=q.dtype)
            ridge = max(self.eps, 1e-2)
            s_mm_pinv = torch.linalg.solve(gram + ridge * eye, s_mm_t)

            kv = torch.matmul(s_mk, v)
            mid = torch.matmul(s_mm_pinv, kv)
            out = torch.matmul(s_qm, mid)

            ones_m = torch.ones((m, 1), device=q.device, dtype=q.dtype)
            denom = torch.matmul(s_qm, torch.matmul(s_mm_pinv, ones_m))
            safe_denom = denom.clamp(min=0.1)
            return out / safe_denom

        def _forward_causal(self, q: Any, k: Any, v: Any) -> Any:
            bsz, heads, seq_len, head_dim = q.shape
            if seq_len == 0:
                return v.new_empty((bsz, heads, 0, v.shape[-1]))
            scale = 1.0 / math.sqrt(float(head_dim))
            phi_q = _born_positive_features(q * scale, self.eps)
            phi_k = _born_positive_features(k * scale, self.eps)

            chunk = self._causal_chunk_size
            if seq_len <= chunk:
                scores = torch.matmul(phi_q, phi_k.transpose(-1, -2)).tril()
                num = torch.matmul(scores, v)
                den = scores.sum(dim=-1, keepdim=True) + self.eps
                return num / den

            q_chunks = phi_q.split(chunk, dim=2)
            k_chunks = phi_k.split(chunk, dim=2)
            v_chunks = v.split(chunk, dim=2)
            num_chunks = len(q_chunks)
            running_kv = None
            running_k = None
            outputs = []
            for idx in range(num_chunks):
                q_c = q_chunks[idx]
                k_c = k_chunks[idx]
                v_c = v_chunks[idx]
                scores = torch.matmul(q_c, k_c.transpose(-1, -2)).tril()
                num = torch.matmul(scores, v_c)
                den = scores.sum(dim=-1, keepdim=True)
                if running_kv is not None:
                    num = num + torch.matmul(q_c, running_kv)
                    den = den + torch.matmul(q_c, running_k.unsqueeze(-1))
                outputs.append(num / (den + self.eps))
                if idx + 1 < num_chunks:
                    delta_kv = torch.matmul(k_c.transpose(-1, -2), v_c)
                    delta_k = k_c.sum(dim=-2)
                    if running_kv is None:
                        running_kv = delta_kv
                        running_k = delta_k
                    else:
                        running_kv = running_kv + delta_kv
                        running_k = running_k + delta_k
            return torch.cat(outputs, dim=2)

        def forward(self, x: Any) -> Any:
            """Apply linear-complexity multi-head attention to ``x`` of shape ``(B, T, d_model)``."""
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValidationError(
                    f"Expected x of shape (B, T, {self.d_model}); got {tuple(x.shape)}."
                )
            bsz, seq_len, _ = x.shape
            out_dtype = _target_output_dtype(torch, x)
            if seq_len == 0:
                return x.new_empty((bsz, 0, self.d_model), dtype=out_dtype)

            q = (
                self.q_proj(x)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            k = (
                self.k_proj(x)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            v = (
                self.v_proj(x)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )

            work_dtype, _ = _work_dtypes(torch, out_dtype)
            with _autocast_disabled(torch, x.device.type):
                q_f = q.to(dtype=work_dtype)
                k_f = k.to(dtype=work_dtype)
                v_f = v.to(dtype=work_dtype)
                if self.causal:
                    ctx_f = self._forward_causal(q_f, k_f, v_f)
                else:
                    ctx_f = self._forward_bidirectional(q_f, k_f, v_f)

            ctx = ctx_f.to(dtype=out_dtype)
            ctx = self.attn_dropout(ctx)
            merged = ctx.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.d_model)
            return self.out_proj(merged)

        def extra_repr(self) -> str:
            return (
                f"d_model={self.d_model}, num_heads={self.num_heads}, "
                f"num_landmarks={self.num_landmarks}, causal={self.causal}, "
                f"dropout={self.dropout_p}"
            )

    TorchQuantumNystromAttention.__name__ = "TorchQuantumNystromAttention"
    TorchQuantumNystromAttention.__qualname__ = "TorchQuantumNystromAttention"
    return TorchQuantumNystromAttention


def _build_hybrid_transformer_block_cls() -> type:
    torch, nn, F = _import_torch()
    from .ecosystem import MPOLinear

    RMSNormCls = _build_rmsnorm_cls()
    SSMCls = _get_cached_class("TorchUnitarySpectralSSM")
    NystromCls = _get_cached_class("TorchQuantumNystromAttention")

    class _SwiGLUFFN(nn.Module):
        def __init__(
            self,
            d_model: int,
            d_ff: int,
            *,
            kind: Literal["mpo", "standard"],
            mpo_bond_dim: int,
            dropout: float,
        ) -> None:
            super().__init__()
            if kind == "mpo":
                self.gate_proj = MPOLinear(d_model, d_ff, bond_dim=mpo_bond_dim, bias=False)
                self.up_proj = MPOLinear(d_model, d_ff, bond_dim=mpo_bond_dim, bias=False)
                self.down_proj = MPOLinear(d_ff, d_model, bond_dim=mpo_bond_dim, bias=False)
            else:
                self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
                self.up_proj = nn.Linear(d_model, d_ff, bias=False)
                self.down_proj = nn.Linear(d_ff, d_model, bias=False)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        def forward(self, x: Any) -> Any:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if (
                not getattr(gate, "is_meta", False)
                and gate.dtype != torch.float64
                and not getattr(torch.compiler, "is_compiling", lambda: False)()
                and (gate.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            ):
                from ._triton_hybrid import _should_use_triton, triton_swiglu

                if _should_use_triton(gate):
                    hidden = triton_swiglu(gate, up)
                    return self.down_proj(self.dropout(hidden))
            hidden = F.silu(gate) * up
            return self.down_proj(self.dropout(hidden))

    class HybridQuantumTransformerBlock(nn.Module):
        """Pre-RMSNorm Transformer block combining quantum spectral mixing with MPO/dense FFN.

        Applies:
            ``x = x + mixer(norm1(x))``
            ``x = x + ffn(norm2(x))``
        with ``mixer in {"ssm", "nystrom"}`` and ``ffn in {"mpo", "standard"}``.
        """

        def __init__(
            self,
            d_model: int,
            *,
            mixer: Literal["ssm", "nystrom"] = "ssm",
            ffn: Literal["mpo", "standard"] = "mpo",
            d_state: int = 64,
            num_heads: int = 8,
            num_landmarks: int = 32,
            causal: bool = True,
            ffn_mult: int = 4,
            mpo_bond_dim: int = 4,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = _validate_positive_int(d_model, "d_model")
            if mixer not in ("ssm", "nystrom"):
                raise ValidationError(f"mixer must be 'ssm' or 'nystrom'; got {mixer!r}.")
            if ffn not in ("mpo", "standard"):
                raise ValidationError(f"ffn must be 'mpo' or 'standard'; got {ffn!r}.")
            if not isinstance(causal, bool):
                raise ValidationError(f"causal must be a bool; got {type(causal).__name__}.")
            self.mixer_type = mixer
            self.ffn_type = ffn
            self.causal = causal
            self.ffn_mult = _validate_positive_int(ffn_mult, "ffn_mult")
            self.mpo_bond_dim = _validate_positive_int(mpo_bond_dim, "mpo_bond_dim")
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p

            self.norm1 = RMSNormCls(self.d_model)
            self.norm2 = RMSNormCls(self.d_model)
            if mixer == "ssm":
                self.mixer = SSMCls(
                    self.d_model,
                    d_state=d_state,
                    bidirectional=not causal,
                    dropout=drop_p,
                )
            else:
                self.mixer = NystromCls(
                    self.d_model,
                    num_heads=num_heads,
                    num_landmarks=num_landmarks,
                    causal=causal,
                    dropout=drop_p,
                )

            d_ff = self.d_model * self.ffn_mult
            self.ffn = _SwiGLUFFN(
                self.d_model,
                d_ff,
                kind=ffn,
                mpo_bond_dim=self.mpo_bond_dim,
                dropout=drop_p,
            )
            self.resid_dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

        def init_state(
            self,
            batch_size: int,
            device: Any = None,
            dtype: Any = None,
        ) -> Any:
            """Allocate initial recurrent state when using the causal SSM mixer."""
            if self.mixer_type != "ssm" or not self.causal:
                raise ValidationError(
                    "init_state() is only supported for mixer='ssm' with causal=True."
                )
            return self.mixer.init_state(batch_size, device=device, dtype=dtype)

        def forward(
            self,
            x: Any,
            state: Any = None,
            return_state: bool = False,
        ) -> Any:
            """Run the Pre-RMSNorm hybrid block on ``x`` of shape ``(B, T, d_model)``."""
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValidationError(
                    f"Expected x of shape (B, T, {self.d_model}); got {tuple(x.shape)}."
                )
            if self.mixer_type != "ssm" and (state is not None or return_state):
                raise ValidationError(
                    "state and return_state=True are only supported when mixer='ssm' and causal=True."
                )
            h = self.norm1(x)
            if self.mixer_type == "ssm":
                if return_state:
                    mixed, next_state = self.mixer(h, state=state, return_state=True)
                else:
                    mixed = self.mixer(h, state=state, return_state=False)
                    next_state = None
            else:
                mixed = self.mixer(h)
                next_state = None

            x = x + self.resid_dropout(mixed)
            x = x + self.resid_dropout(self.ffn(self.norm2(x)))
            if return_state:
                return x, next_state
            return x

        def step(self, x_t: Any, state: Any = None) -> tuple[Any, Any]:
            """Exact O(1) autoregressive token step when ``mixer='ssm'`` and ``causal=True``."""
            if self.mixer_type != "ssm" or not self.causal:
                raise ValidationError(
                    "step() is only supported when mixer='ssm' and causal=True."
                )
            if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
                raise ValidationError(
                    f"Expected x_t of shape (B, {self.d_model}); got {tuple(x_t.shape)}."
                )
            mixed, next_state = self.mixer.step(self.norm1(x_t), state=state)
            x_t = x_t + self.resid_dropout(mixed)
            x_t = x_t + self.resid_dropout(self.ffn(self.norm2(x_t)))
            return x_t, next_state

        def extra_repr(self) -> str:
            return (
                f"d_model={self.d_model}, mixer={self.mixer_type!r}, "
                f"ffn={self.ffn_type!r}, causal={self.causal}"
            )

    HybridQuantumTransformerBlock.__name__ = "HybridQuantumTransformerBlock"
    HybridQuantumTransformerBlock.__qualname__ = "HybridQuantumTransformerBlock"
    return HybridQuantumTransformerBlock


_BUILDERS = {
    "TorchUnitarySpectralSSM": _build_unitary_spectral_ssm_cls,
    "TorchQuantumNystromAttention": _build_quantum_nystrom_attention_cls,
    "HybridQuantumTransformerBlock": _build_hybrid_transformer_block_cls,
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
