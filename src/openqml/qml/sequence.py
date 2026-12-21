"""Quantum-Classical Hybrid Sequence Models: Hamiltonian SSM (QSSM) & Gated Quantum Linear
Attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .._math import softplus as _softplus
from .._random import resolve_seed
from ..errors import ValidationError


def _as_finite_real_array(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be a real numeric array (not bool or complex).")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real values.")
    return arr


def _validate_int(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _validate_real(value, name: str, *, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite real number.")
    val = float(value)
    if not np.isfinite(val) or (strictly_positive and val <= 0.0):
        raise ValidationError(
            f"{name} must be finite and strictly positive."
            if strictly_positive
            else f"{name} must be a finite real number."
        )
    return val


def _phi1_complex(z: np.ndarray) -> np.ndarray:
    """Numerically stable (exp(z) - 1) / z with Taylor fallback for |z| < 1e-4."""
    z_sq = z.real * z.real + z.imag * z.imag
    small = z_sq < 1e-8
    if not np.any(small):
        return np.expm1(z) / z
    out = np.empty_like(z)
    large = ~small
    out[large] = np.expm1(z[large]) / z[large]
    zs = z[small]
    out[small] = 1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs / 24.0))
    return out


def _exp_and_phi1_complex(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (exp(z), (exp(z) - 1) / z) reusing exp(z) with Taylor fallback for |z| < 1e-4."""
    a_bar = np.exp(z)
    z_sq = z.real * z.real + z.imag * z.imag
    small = z_sq < 1e-8
    if not np.any(small):
        return a_bar, (a_bar - 1.0) / z
    phi = np.empty_like(z)
    large = ~small
    phi[large] = (a_bar[large] - 1.0) / z[large]
    zs = z[small]
    phi[small] = 1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs / 24.0))
    return a_bar, phi


def _numpy_complex_affine_scan(a_bar: np.ndarray, b_bar: np.ndarray) -> np.ndarray:
    """Chunkwise-parallel associative scan for h_t = a_t * h_{t-1} + b_t on (B, L, S)."""
    bsz, seq_len, d_state = a_bar.shape
    if seq_len == 0:
        return np.empty_like(b_bar)
    if seq_len == 1:
        return b_bar.copy()

    if seq_len <= 16:
        a = a_bar.copy()
        h = b_bar.copy()
        step = 1
        while step < seq_len:
            a_cur = a[:, step:, :]
            h_upd = a_cur * h[:, :-step, :]
            a_upd = a_cur * a[:, :-step, :]
            h[:, step:, :] += h_upd
            a[:, step:, :] = a_upd
            step <<= 1
        return h

    chunk = 16
    n_chunks = (seq_len + chunk - 1) // chunk
    pad = n_chunks * chunk - seq_len
    if pad > 0:
        a_pad = np.empty((bsz, n_chunks * chunk, d_state), dtype=np.complex128)
        h_pad = np.empty((bsz, n_chunks * chunk, d_state), dtype=np.complex128)
        a_pad[:, :seq_len, :] = a_bar
        a_pad[:, seq_len:, :] = 1.0 + 0.0j
        h_pad[:, :seq_len, :] = b_bar
        h_pad[:, seq_len:, :] = 0.0 + 0.0j
    else:
        a_pad = a_bar.copy()
        h_pad = b_bar.copy()

    a_c = a_pad.reshape(bsz, n_chunks, chunk, d_state)
    h_c = h_pad.reshape(bsz, n_chunks, chunk, d_state)

    step = 1
    while step < chunk:
        a_cur = a_c[:, :, step:, :]
        h_upd = a_cur * h_c[:, :, :-step, :]
        a_upd = a_cur * a_c[:, :, :-step, :]
        h_c[:, :, step:, :] += h_upd
        a_c[:, :, step:, :] = a_upd
        step <<= 1

    h_carry = _numpy_complex_affine_scan(a_c[:, :, -1, :], h_c[:, :, -1, :])
    h_c[:, 1:, :, :] += a_c[:, 1:, :, :] * h_carry[:, :-1, None, :]

    out = h_c.reshape(bsz, n_chunks * chunk, d_state)
    return out[:, :seq_len, :] if pad > 0 else out


@dataclass(frozen=True)
class HamiltonianSSMParams:
    """Parameters for a dissipative Quantum Selective State-Space Model (QSSM)."""

    w_delta: np.ndarray  # (d_model, d_state)
    b_delta: np.ndarray  # (d_state,)
    w_omega: np.ndarray  # (d_model, d_state)
    b_omega: np.ndarray  # (d_state,)
    w_gamma: np.ndarray  # (d_model, d_state)
    b_gamma: np.ndarray  # (d_state,)
    w_b: np.ndarray  # (d_model, d_state)
    w_c: np.ndarray  # (d_state, d_model)
    d_skip: np.ndarray  # (d_model,)
    h_coupling: np.ndarray | None = None  # optional Hermitian (d_state, d_state) for Cayley mode


class HamiltonianSSMPlan:
    """Dissipative Hamiltonian State-Space Mixer (QSSM) with strict Lyapunov stability.

    Evolves a complex latent state h(t) in C^{d_state} under:
        dh/dt = (-i H(x_t) - Gamma(x_t)) h(t) + B(x_t) x(t)
        y(t)  = Re(C h(t)) + D * x(t)
    with strictly positive damping Gamma(x_t) = softplus(...) + 1e-4 so every
    discretized transition satisfies rho(A_bar_t) < 1 identically.

    Supports:
    - ``"zoh_diag"``: Exact zero-order-hold diagonal Hamiltonian discretization
      with Taylor-guarded (exp(z)-1)/z.
    - ``"cayley"``: Unitary-preserving Cayley step for coupled Hermitian H.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        *,
        discretization: Literal["zoh_diag", "cayley"] = "zoh_diag",
        damping_floor: float = 1e-4,
    ) -> None:
        self.d_model = _validate_int(d_model, "d_model", 1)
        self.d_state = _validate_int(d_state, "d_state", 1)
        if discretization not in {"zoh_diag", "cayley"}:
            raise ValidationError("discretization must be 'zoh_diag' or 'cayley'.")
        self.discretization = discretization
        self.damping_floor = _validate_real(damping_floor, "damping_floor", strictly_positive=True)

    def init_params(self, *, seed: int | None = None) -> HamiltonianSSMParams:
        seed = resolve_seed(seed)
        rng = np.random.default_rng(_validate_int(seed, "seed", 0))
        scale_m = 1.0 / np.sqrt(self.d_model)
        scale_s = 1.0 / np.sqrt(self.d_state)
        h_coup = None
        if self.discretization == "cayley":
            raw = rng.normal(0.0, scale_s, size=(self.d_state, self.d_state)) + 1.0j * rng.normal(
                0.0, scale_s, size=(self.d_state, self.d_state)
            )
            h_coup = 0.5 * (raw + raw.conj().T)
        return HamiltonianSSMParams(
            w_delta=rng.normal(0.0, scale_m, size=(self.d_model, self.d_state)),
            b_delta=np.full(self.d_state, -1.0, dtype=np.float64),
            w_omega=rng.normal(0.0, scale_m, size=(self.d_model, self.d_state)),
            b_omega=np.linspace(0.1, np.pi, self.d_state, dtype=np.float64),
            w_gamma=rng.normal(0.0, scale_m, size=(self.d_model, self.d_state)),
            b_gamma=np.full(self.d_state, -0.5, dtype=np.float64),
            w_b=rng.normal(0.0, scale_m, size=(self.d_model, self.d_state)),
            w_c=rng.normal(0.0, scale_s, size=(self.d_state, self.d_model)),
            d_skip=np.ones(self.d_model, dtype=np.float64),
            h_coupling=h_coup,
        )

    def forward(
        self,
        x: np.ndarray,
        params: HamiltonianSSMParams,
        *,
        return_state: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run the QSSM over sequence x of shape (L, d_model) or (B, L, d_model)."""
        arr = _as_finite_real_array(x, "x")
        unbatched = arr.ndim == 2
        if unbatched:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[2] != self.d_model:
            raise ValidationError(f"Expected x shape (..., L, {self.d_model}), got {arr.shape}.")
        bsz, seq_len, _ = arr.shape

        if seq_len == 0:
            outputs = np.empty((bsz, 0, self.d_model), dtype=np.float64)
            h = np.zeros((bsz, self.d_state), dtype=np.complex128)
            if unbatched:
                outputs = outputs[0]
                h = h[0]
            return (outputs, h) if return_state else outputs

        # Fused input projection across (B*L, d_model) in a single BLAS GEMM
        arr_2d = np.ascontiguousarray(arr.reshape(bsz * seq_len, self.d_model))
        w_in = np.concatenate((params.w_delta, params.w_omega, params.w_gamma, params.w_b), axis=1)
        proj = (arr_2d @ w_in).reshape(bsz, seq_len, 4, self.d_state)

        delta = _softplus(proj[:, :, 0, :] + params.b_delta)  # (B, L, S)
        omega = proj[:, :, 1, :] + params.b_omega  # (B, L, S)
        gamma = _softplus(proj[:, :, 2, :] + params.b_gamma) + self.damping_floor  # (B, L, S)
        u_in = proj[:, :, 3, :]  # (B, L, S)

        if self.discretization == "zoh_diag":
            z = delta * (-1.0j * omega - gamma)  # Re(z) < 0 strictly
            a_bar, phi1 = _exp_and_phi1_complex(z)
            b_bar = (delta * u_in) * phi1
            h_seq = _numpy_complex_affine_scan(a_bar, b_bar)
            h = h_seq[:, -1, :]
        else:
            eye = np.eye(self.d_state, dtype=np.complex128)
            h_base = (
                np.zeros((self.d_state, self.d_state), dtype=np.complex128)
                if params.h_coupling is None
                else 0.5 * (params.h_coupling + params.h_coupling.conj().T)
            )
            dt_all = np.mean(delta, axis=2)  # (B, L)
            gen_diag = 1.0j * omega + gamma  # (B, L, S)
            dt_u = (dt_all[:, :, None] * u_in).astype(np.complex128)
            diag_idx = np.arange(self.d_state)
            h_base_i = 1.0j * h_base

            h = np.zeros((bsz, self.d_state), dtype=np.complex128)
            h_seq = np.empty((bsz, seq_len, self.d_state), dtype=np.complex128)
            chunk = 64
            for t0 in range(0, seq_len, chunk):
                t1 = min(t0 + chunk, seq_len)
                c_len = t1 - t0
                gen = np.broadcast_to(h_base_i, (bsz, c_len, self.d_state, self.d_state)).copy()
                gen[:, :, diag_idx, diag_idx] += gen_diag[:, t0:t1, :]
                half_dt_gen = (0.5 * dt_all[:, t0:t1])[:, :, None, None] * gen
                lhs = eye + half_dt_gen
                rhs = eye - half_dt_gen
                for k in range(c_len):
                    rhs_vec = (rhs[:, k] @ h[:, :, None])[:, :, 0] + dt_u[:, t0 + k, :]
                    h = np.linalg.solve(lhs[:, k], rhs_vec[:, :, None])[:, :, 0]
                    h_seq[:, t0 + k, :] = h

        # Single fused output projection GEMM over (B*L, d_state)
        h_2d = h_seq.reshape(bsz * seq_len, self.d_state)
        if np.iscomplexobj(params.w_c):
            y_flat = np.real(h_2d @ params.w_c)
        else:
            y_flat = np.ascontiguousarray(h_2d.real) @ params.w_c
        outputs = y_flat.reshape(bsz, seq_len, self.d_model) + arr * params.d_skip

        if unbatched:
            outputs = outputs[0]
            h = h[0]
        return (outputs, h) if return_state else outputs

    def spectral_radius_bound(self, x: np.ndarray, params: HamiltonianSSMParams) -> float:
        """Verify strict Lyapunov stability max_t |A_bar_t| < 1."""
        arr = _as_finite_real_array(x, "x")
        if arr.ndim not in (2, 3) or arr.shape[-1] != self.d_model or arr.size == 0:
            raise ValidationError(
                f"Expected non-empty x shape (..., L, {self.d_model}), got {arr.shape}."
            )
        if arr.ndim == 2:
            arr = arr[None, :, :]
        bsz, seq_len, _ = arr.shape
        n_total = bsz * seq_len
        arr_2d = np.ascontiguousarray(arr.reshape(n_total, self.d_model))

        if self.discretization == "cayley":
            w_in = np.concatenate((params.w_delta, params.w_omega, params.w_gamma), axis=1)
            proj = (arr_2d @ w_in).reshape(n_total, 3, self.d_state)
            delta = _softplus(proj[:, 0, :] + params.b_delta)
            omega = proj[:, 1, :] + params.b_omega
            gamma = _softplus(proj[:, 2, :] + params.b_gamma) + self.damping_floor

            dt_all = np.mean(delta, axis=1)  # (N,)
            gen_diag = 1.0j * omega + gamma  # (N, S)
            eye = np.eye(self.d_state, dtype=np.complex128)
            h_base_i = (
                np.zeros((self.d_state, self.d_state), dtype=np.complex128)
                if params.h_coupling is None
                else 0.5j * (params.h_coupling + params.h_coupling.conj().T)
            )
            diag_idx = np.arange(self.d_state)
            max_sr = 0.0
            chunk = 256
            for i0 in range(0, n_total, chunk):
                i1 = min(i0 + chunk, n_total)
                c_len = i1 - i0
                gen = np.broadcast_to(h_base_i, (c_len, self.d_state, self.d_state)).copy()
                gen[:, diag_idx, diag_idx] += gen_diag[i0:i1]
                half_dt_gen = (0.5 * dt_all[i0:i1])[:, None, None] * gen
                lhs = eye + half_dt_gen
                rhs = eye - half_dt_gen
                a_bar = np.linalg.solve(lhs, rhs)
                sr = float(np.max(np.abs(np.linalg.eigvals(a_bar))))
                if sr > max_sr:
                    max_sr = sr
            return max_sr

        w_dg = np.concatenate((params.w_delta, params.w_gamma), axis=1)
        proj = (arr_2d @ w_dg).reshape(n_total, 2, self.d_state)
        delta = _softplus(proj[:, 0, :] + params.b_delta)
        gamma = _softplus(proj[:, 1, :] + params.b_gamma) + self.damping_floor
        return float(np.max(np.exp(-delta * gamma)))


class QuantumLinearAttentionPlan:
    """Gated causal linear attention with strictly non-negative quantum feature maps.

    Implements O(L * D * d_v) causal recurrence:
        S_t = decay_t * S_{t-1} + phi_K(x_t) v_t^T
        z_t = decay_t * z_{t-1} + phi_K(x_t)
        y_t = (phi_Q(x_t)^T S_t) / (phi_Q(x_t)^T z_t + eps)
    where phi(x) is either Born-rule probabilities |<b|U(x)|0>|^2 or
    exponentiated Bloch features exp(beta * r(x) - max) > 0.
    """

    def __init__(
        self,
        *,
        feature_map: Literal["born", "bloch_exp"] = "bloch_exp",
        beta: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        if feature_map not in {"born", "bloch_exp"}:
            raise ValidationError("feature_map must be 'born' or 'bloch_exp'.")
        self.feature_map = feature_map
        self.beta = _validate_real(beta, "beta")
        self.eps = _validate_real(eps, "eps", strictly_positive=True)

    def _positive_features(self, z: np.ndarray) -> np.ndarray:
        if self.feature_map == "born":
            # Map real vector z -> normalized quantum Born probabilities via cos/sin amplitudes
            amps = np.concatenate([np.cos(z), np.sin(z)], axis=-1)
            probs = amps * amps
            return probs / (np.sum(probs, axis=-1, keepdims=True) + self.eps)
        # Stabilized exponentiated Bloch map: exp(beta * tanh(z) - max)
        bloch = np.tanh(z) * self.beta
        bloch = bloch - np.max(bloch, axis=-1, keepdims=True)
        return np.exp(bloch)

    def forward(
        self,
        queries: np.ndarray,
        keys: np.ndarray,
        values: np.ndarray,
        *,
        decay_logits: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute gated causal quantum linear attention over (..., L, d) arrays."""
        q = _as_finite_real_array(queries, "queries")
        k = _as_finite_real_array(keys, "keys")
        v = _as_finite_real_array(values, "values")
        if q.ndim != k.ndim or q.ndim != v.ndim:
            raise ValidationError(
                "queries, keys, and values must have the same number of dimensions."
            )
        unbatched = q.ndim == 2
        if unbatched:
            q, k, v = q[None, :, :], k[None, :, :], v[None, :, :]
        if q.ndim != 3 or k.shape != q.shape or v.shape[:2] != q.shape[:2]:
            raise ValidationError(
                "queries and keys must have matching (B, L, d_k) shapes and values "
                "must match (B, L, d_v)."
            )
        if q.shape[-1] < 1 or v.shape[-1] < 1:
            raise ValidationError("queries, keys, and values must have feature dimension >= 1.")
        bsz, seq_len, _ = q.shape
        d_val = v.shape[-1]

        d_arr: np.ndarray | None = None
        if decay_logits is not None:
            d_arr = _as_finite_real_array(decay_logits, "decay_logits")
            if unbatched and d_arr.ndim == 1:
                d_arr = d_arr[None, :]
            if d_arr.shape != (bsz, seq_len):
                raise ValidationError(
                    f"decay_logits must have shape {(bsz, seq_len)}, got {d_arr.shape}."
                )

        if seq_len == 0:
            out = np.empty((bsz, 0, d_val), dtype=np.float64)
            return out[0] if unbatched else out

        phi_q = self._positive_features(q)
        phi_k = self._positive_features(k)
        d_feat = phi_q.shape[-1]

        # Chunkwise-parallel BLAS GEMM scan with augmented value [V, 1] fusing num & den
        chunk = min(64, seq_len)
        n_chunks = (seq_len + chunk - 1) // chunk
        l_pad = n_chunks * chunk

        if l_pad > seq_len:
            q_pad = np.zeros((bsz, l_pad, d_feat), dtype=np.float64)
            k_pad = np.zeros((bsz, l_pad, d_feat), dtype=np.float64)
            q_pad[:, :seq_len, :] = phi_q
            k_pad[:, :seq_len, :] = phi_k
        else:
            q_pad = phi_q
            k_pad = phi_k

        v_aug = np.zeros((bsz, l_pad, d_val + 1), dtype=np.float64)
        v_aug[:, :seq_len, :d_val] = v
        v_aug[:, :seq_len, d_val] = 1.0

        q_c = q_pad.reshape(bsz, n_chunks, chunk, d_feat)
        k_c = k_pad.reshape(bsz, n_chunks, chunk, d_feat)
        v_c = v_aug.reshape(bsz, n_chunks, chunk, d_val + 1)

        if d_arr is None:
            tril_ones = np.tril(np.ones((chunk, chunk), dtype=np.float64))
            attn = (q_c @ k_c.swapaxes(-1, -2)) * tril_ones
            out_aug = attn @ v_c
            if n_chunks > 1:
                delta_s = k_c.swapaxes(-1, -2) @ v_c
                s_prev = np.cumsum(delta_s[:, :-1], axis=1)
                out_aug[:, 1:] += q_c[:, 1:] @ s_prev
        else:
            # Exact log(sigmoid(d)) = -softplus(-d) <= 0 avoids underflow in decay ratios
            log_g = -_softplus(-d_arr)
            if l_pad > seq_len:
                log_g_pad = np.zeros((bsz, l_pad), dtype=np.float64)
                log_g_pad[:, :seq_len] = log_g
            else:
                log_g_pad = log_g
            log_g_c = log_g_pad.reshape(bsz, n_chunks, chunk)
            csum = np.cumsum(log_g_c, axis=-1)  # (B, n_chunks, C)

            tril_mask = np.tril(np.ones((chunk, chunk), dtype=bool))
            diff = csum[:, :, :, None] - csum[:, :, None, :]
            decay_mat = np.where(tril_mask, np.exp(np.where(tril_mask, diff, 0.0)), 0.0)

            attn = (q_c @ k_c.swapaxes(-1, -2)) * decay_mat
            out_aug = attn @ v_c

            if n_chunks > 1:
                p_c = np.exp(csum)  # (B, n_chunks, C)
                e_c = np.exp(csum[:, :, -1:] - csum)  # (B, n_chunks, C)
                g_c = p_c[:, :, -1]  # (B, n_chunks)

                k_scaled = k_c * e_c[:, :, :, None]
                delta_s = k_scaled.swapaxes(-1, -2) @ v_c

                s_prev = np.empty((bsz, n_chunks - 1, d_feat, d_val + 1), dtype=np.float64)
                s_cur = np.zeros((bsz, d_feat, d_val + 1), dtype=np.float64)
                for c in range(n_chunks - 1):
                    s_cur = g_c[:, c, None, None] * s_cur + delta_s[:, c]
                    s_prev[:, c] = s_cur

                q_scaled = q_c[:, 1:] * p_c[:, 1:, :, None]
                out_aug[:, 1:] += q_scaled @ s_prev

        out_flat = out_aug.reshape(bsz, l_pad, d_val + 1)[:, :seq_len, :]
        out = out_flat[:, :, :d_val] / (out_flat[:, :, d_val : d_val + 1] + self.eps)
        return out[0] if unbatched else out


def build_torch_hamiltonian_ssm(d_model: int, d_state: int, *, damping_floor: float = 1e-4):
    """Construct a PyTorch nn.Module implementing the dissipative Hamiltonian SSM."""
    d_model = _validate_int(d_model, "d_model", 1)
    d_state = _validate_int(d_state, "d_state", 1)
    damping_floor = _validate_real(damping_floor, "damping_floor", strictly_positive=True)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _torch_complex_affine_scan(a_re, a_im, b_re, b_im):
        bsz, seq_len, state_dim = a_re.shape
        if seq_len <= 1:
            return b_re, b_im

        if seq_len <= 32:
            ar, ai, br, bi = a_re, a_im, b_re, b_im
            step = 1
            while step < seq_len:
                ar_c = ar[:, step:]
                ai_c = ai[:, step:]
                ar_p = ar[:, :-step]
                ai_p = ai[:, :-step]
                br_p = br[:, :-step]
                bi_p = bi[:, :-step]
                new_br = br[:, step:] + (ar_c * br_p - ai_c * bi_p)
                new_bi = bi[:, step:] + (ar_c * bi_p + ai_c * br_p)
                new_ar = ar_c * ar_p - ai_c * ai_p
                new_ai = ar_c * ai_p + ai_c * ar_p
                br = torch.cat((br[:, :step], new_br), dim=1)
                bi = torch.cat((bi[:, :step], new_bi), dim=1)
                ar = torch.cat((ar[:, :step], new_ar), dim=1)
                ai = torch.cat((ai[:, :step], new_ai), dim=1)
                step <<= 1
            return br, bi

        chunk = 32
        n_chunks = (seq_len + chunk - 1) // chunk
        pad = n_chunks * chunk - seq_len
        if pad > 0:
            ones_pad = a_re.new_ones((bsz, pad, state_dim))
            zeros_pad = a_re.new_zeros((bsz, pad, state_dim))
            ar = torch.cat((a_re, ones_pad), dim=1)
            ai = torch.cat((a_im, zeros_pad), dim=1)
            br = torch.cat((b_re, zeros_pad), dim=1)
            bi = torch.cat((b_im, zeros_pad), dim=1)
        else:
            ar, ai, br, bi = a_re, a_im, b_re, b_im

        ar = ar.reshape(bsz, n_chunks, chunk, state_dim)
        ai = ai.reshape(bsz, n_chunks, chunk, state_dim)
        br = br.reshape(bsz, n_chunks, chunk, state_dim)
        bi = bi.reshape(bsz, n_chunks, chunk, state_dim)

        step = 1
        while step < chunk:
            ar_c = ar[:, :, step:]
            ai_c = ai[:, :, step:]
            ar_p = ar[:, :, :-step]
            ai_p = ai[:, :, :-step]
            br_p = br[:, :, :-step]
            bi_p = bi[:, :, :-step]
            new_br = br[:, :, step:] + (ar_c * br_p - ai_c * bi_p)
            new_bi = bi[:, :, step:] + (ar_c * bi_p + ai_c * br_p)
            new_ar = ar_c * ar_p - ai_c * ai_p
            new_ai = ar_c * ai_p + ai_c * ar_p
            br = torch.cat((br[:, :, :step], new_br), dim=2)
            bi = torch.cat((bi[:, :, :step], new_bi), dim=2)
            ar = torch.cat((ar[:, :, :step], new_ar), dim=2)
            ai = torch.cat((ai[:, :, :step], new_ai), dim=2)
            step <<= 1

        carry_r, carry_i = _torch_complex_affine_scan(
            ar[:, :, -1, :], ai[:, :, -1, :], br[:, :, -1, :], bi[:, :, -1, :]
        )
        prev_r = carry_r[:, :-1, None, :]
        prev_i = carry_i[:, :-1, None, :]
        hr_rest = br[:, 1:] + (ar[:, 1:] * prev_r - ai[:, 1:] * prev_i)
        hi_rest = bi[:, 1:] + (ar[:, 1:] * prev_i + ai[:, 1:] * prev_r)
        hr = torch.cat((br[:, :1], hr_rest), dim=1).reshape(bsz, n_chunks * chunk, state_dim)
        hi = torch.cat((bi[:, :1], hi_rest), dim=1).reshape(bsz, n_chunks * chunk, state_dim)
        if pad > 0:
            hr = hr[:, :seq_len, :]
            hi = hi[:, :seq_len, :]
        return hr, hi

    class TorchHamiltonianSSM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.damping_floor = damping_floor
            self.proj_delta = nn.Linear(d_model, d_state)
            self.proj_omega = nn.Linear(d_model, d_state)
            self.proj_gamma = nn.Linear(d_model, d_state)
            self.proj_b = nn.Linear(d_model, d_state, bias=False)
            self.proj_c = nn.Linear(d_state, d_model, bias=False)
            self.d_skip = nn.Parameter(torch.ones(d_model))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            unbatched = x.ndim == 2
            if unbatched:
                x = x.unsqueeze(0)
            if x.ndim != 3 or x.shape[2] != self.d_model:
                raise ValidationError(
                    f"Expected x shape (..., L, {self.d_model}), got {tuple(x.shape)}."
                )
            bsz, seq_len, _ = x.shape
            if seq_len == 0:
                y = x.new_empty((bsz, 0, self.d_model))
                return y[0] if unbatched else y

            # Fused input projection in a single GEMM
            w_in = torch.cat(
                (
                    self.proj_delta.weight,
                    self.proj_omega.weight,
                    self.proj_gamma.weight,
                    self.proj_b.weight,
                ),
                dim=0,
            )
            proj = F.linear(x, w_in)
            p_delta, p_omega, p_gamma, u_in = proj.split(self.d_state, dim=-1)
            delta = F.softplus(p_delta + self.proj_delta.bias)
            omega = p_omega + self.proj_omega.bias
            gamma = F.softplus(p_gamma + self.proj_gamma.bias) + self.damping_floor

            # Real/imag recurrence for broad PyTorch autograd/compile compatibility
            z_re = -delta * gamma
            z_im = -delta * omega
            decay = torch.exp(z_re)
            a_re = decay * torch.cos(z_im)
            a_im = decay * torch.sin(z_im)

            # Stable (exp(z) - 1) / z where z = -delta*gamma - i*delta*omega
            z_norm_sq = z_re * z_re + z_im * z_im
            small = z_norm_sq < 1e-8
            safe_sq = torch.where(small, torch.ones_like(z_norm_sq), z_norm_sq)
            expm1_re = a_re - 1.0
            expm1_im = a_im
            phi_re = torch.where(
                small,
                1.0 + 0.5 * z_re,
                (expm1_re * z_re + expm1_im * z_im) / safe_sq,
            )
            phi_im = torch.where(
                small,
                0.5 * z_im,
                (expm1_im * z_re - expm1_re * z_im) / safe_sq,
            )
            du = delta * u_in
            b_re = du * phi_re
            b_im = du * phi_im

            h_re, _ = _torch_complex_affine_scan(a_re, a_im, b_re, b_im)
            y = self.proj_c(h_re) + x * self.d_skip
            return y[0] if unbatched else y

    return TorchHamiltonianSSM()


def jax_hamiltonian_ssm(x, params: dict, *, damping_floor: float = 1e-4):
    """JAX-differentiable associative-scan dissipative Hamiltonian SSM."""
    import jax
    import jax.numpy as jnp

    unbatched = x.ndim == 2
    x_in = x[None, :, :] if unbatched else x

    delta = jax.nn.softplus(x_in @ params["w_delta"] + params["b_delta"])
    omega = x_in @ params["w_omega"] + params["b_omega"]
    gamma = jax.nn.softplus(x_in @ params["w_gamma"] + params["b_gamma"]) + damping_floor
    u_in = (x_in @ params["w_b"]).astype(
        jnp.complex128 if x_in.dtype == jnp.float64 else jnp.complex64
    )

    z = delta * (-1.0j * omega - gamma)
    a_bar = jnp.exp(z)
    small = jnp.abs(z) < 1e-4
    z_safe = jnp.where(small, 1.0 + 0.0j, z)
    phi1 = jnp.where(small, 1.0 + 0.5 * z + (z * z) / 6.0, jnp.expm1(z_safe) / z_safe)
    b_bar = delta * phi1 * u_in

    def _combine(left, right):
        a1, b1 = left
        a2, b2 = right
        return a2 * a1, a2 * b1 + b2

    _, h_seq = jax.lax.associative_scan(_combine, (a_bar, b_bar), axis=1)
    y = jnp.real(h_seq @ params["w_c"]) + x_in * params["d_skip"]
    return y[0] if unbatched else y


__all__ = [
    "HamiltonianSSMParams",
    "HamiltonianSSMPlan",
    "QuantumLinearAttentionPlan",
    "UnitarySpectralSSMLayer",
    "build_torch_hamiltonian_ssm",
    "jax_hamiltonian_ssm",
]


class UnitarySpectralSSMLayer:
    """Continuous-Time Unitary / Hamiltonian Spectral State-Space Model (O(L log L) parallel FFT
    scan).

    Evolves complex hidden state ``h(t) in C^D`` under a strictly Hermitian Hamiltonian
    ``H = 0.5 * (A + A^H)`` so the discrete transition ``U(dt) = exp(-i * dt * H)`` is
    exact unitary (all eigenvalues strictly on the unit circle ``|lambda_k| = 1``), eliminating
    vanishing and exploding gradients over arbitrary sequence lengths ``L``.

    Diagonalizing ``H = V diag(omega) V^H`` enables exact ``O(L log L)`` causal FFT convolution
    (``forward_parallel``) matching step-by-step exact unitary recurrence (``forward_recurrent``)
    to machine precision (``< 1e-12``).
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        output_dim: int,
        *,
        dt: float = 0.1,
        damping: float = 0.0,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        if int(state_dim) < 1 or int(input_dim) < 1 or int(output_dim) < 1:
            raise ValidationError("state_dim, input_dim, and output_dim must be >= 1.")
        self.state_dim = int(state_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        if (
            isinstance(dt, (bool, np.bool_))
            or not isinstance(dt, (int, float, np.number))
            or isinstance(dt, (complex, np.complexfloating))
        ):
            raise ValidationError("dt must be a finite real number > 0.")
        self.dt = float(dt)
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValidationError("dt must be finite and > 0.")
        if (
            isinstance(damping, (bool, np.bool_))
            or not isinstance(damping, (int, float, np.number))
            or isinstance(damping, (complex, np.complexfloating))
        ):
            raise ValidationError("damping must be a finite real number >= 0.")
        self.damping = float(damping)
        if not math.isfinite(self.damping) or self.damping < 0.0:
            raise ValidationError("damping must be finite and >= 0.")
        rng = np.random.default_rng(int(seed))
        scale = 1.0 / math.sqrt(float(self.state_dim))
        a_raw = rng.normal(0.0, scale, size=(self.state_dim, self.state_dim)) + 1j * rng.normal(
            0.0, scale, size=(self.state_dim, self.state_dim)
        )
        self.hamiltonian = 0.5 * (a_raw + a_raw.conj().T)
        self.B = (
            rng.normal(
                0.0, 1.0 / math.sqrt(float(self.input_dim)), size=(self.state_dim, self.input_dim)
            )
            + 1j
            * rng.normal(
                0.0, 1.0 / math.sqrt(float(self.input_dim)), size=(self.state_dim, self.input_dim)
            )
        ).astype(np.complex128)
        self.C = (
            rng.normal(0.0, scale, size=(self.output_dim, self.state_dim))
            + 1j * rng.normal(0.0, scale, size=(self.output_dim, self.state_dim))
        ).astype(np.complex128)
        self._eigvals, self._eigvecs = np.linalg.eigh(self.hamiltonian)
        self._transition_cache: tuple[float, float, np.ndarray, np.ndarray] | None = None
        self._eig_proj_cache: (
            tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        self._rfft_kernel_cache: dict[
            tuple[int, float, float], tuple[int, np.ndarray, np.ndarray]
        ] = {}

    def _get_transition_cached(self) -> tuple[np.ndarray, np.ndarray]:
        cache = self._transition_cache
        if cache is not None and cache[0] == self.dt and cache[1] == self.damping:
            return cache[2], cache[3]
        lam = np.exp((-self.damping - 1j * self._eigvals) * self.dt)
        u_mat = (self._eigvecs * lam[None, :]) @ self._eigvecs.conj().T
        u_t = np.ascontiguousarray(u_mat.T)
        self._transition_cache = (self.dt, self.damping, u_mat, u_t)
        return u_mat, u_t

    def _get_eig_projections(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache = self._eig_proj_cache
        b_id = id(self.B)
        c_id = id(self.C)
        if cache is not None and cache[0] == self.dt and cache[1] == b_id and cache[2] == c_id:
            return cache[3], cache[4], cache[5], cache[6]
        b_eig_dt = (self._eigvecs.conj().T @ self.B) * self.dt  # (D, in)
        c_eig = self.C @ self._eigvecs  # (out, D)
        b_re = np.ascontiguousarray(b_eig_dt.real)
        b_im = np.ascontiguousarray(b_eig_dt.imag)
        c_re = np.ascontiguousarray(c_eig.real)
        c_im = np.ascontiguousarray(c_eig.imag)
        self._eig_proj_cache = (self.dt, b_id, c_id, b_re, b_im, c_re, c_im)
        return b_re, b_im, c_re, c_im

    def _get_rfft_kernel(self, seq_len: int) -> tuple[int, np.ndarray, np.ndarray]:
        key = (seq_len, self.dt, self.damping)
        cached = self._rfft_kernel_cache.get(key)
        if cached is not None:
            return cached
        n_fft = 1 << (2 * seq_len - 1).bit_length()
        log_lam = (-self.damping - 1j * self._eigvals) * self.dt  # (D,)
        ks = np.arange(seq_len, dtype=np.float64)[None, :]  # (1, L)
        kernel = np.exp(log_lam[:, None] * ks)  # (D, L)
        k_re_f = np.fft.rfft(kernel.real, n=n_fft, axis=-1)  # (D, n_rfft)
        k_im_f = np.fft.rfft(kernel.imag, n=n_fft, axis=-1)  # (D, n_rfft)
        if len(self._rfft_kernel_cache) >= 16:
            self._rfft_kernel_cache.clear()
        self._rfft_kernel_cache[key] = (n_fft, k_re_f, k_im_f)
        return n_fft, k_re_f, k_im_f

    @property
    def transition_matrix(self) -> np.ndarray:
        """Exact unitary (or weakly damped) transition matrix U = exp((-damping - i*H)*dt)."""
        u_mat, _ = self._get_transition_cached()
        return u_mat

    def spectral_radius_error(self) -> float:
        """Return max_k ||lambda_k| - exp(-damping*dt)| verifying exact unitarity."""
        lam = np.exp((-self.damping - 1j * self._eigvals) * self.dt)
        target = math.exp(-self.damping * self.dt)
        return float(np.max(np.abs(np.abs(lam) - target)))

    def forward_recurrent(self, inputs: np.ndarray) -> np.ndarray:
        """
        Exact O(L * D^2) step-by-step unitary recurrence y_t = Re(C h_t), h_t = U h_{t-1} + dt B
        u_t.
        """
        u = np.asarray(inputs, dtype=np.float64)
        single = u.ndim == 2
        if single:
            u = u[None, :, :]
        if u.ndim != 3 or u.shape[2] != self.input_dim:
            raise ValidationError(
                f"Expected inputs shape (B, L, {self.input_dim}) or (L, {self.input_dim})."
            )
        if not np.all(np.isfinite(u)):
            raise ValidationError("inputs must contain only finite values.")
        b_sz, seq_len, _ = u.shape
        if seq_len == 0:
            y = np.empty((b_sz, 0, self.output_dim), dtype=np.float64)
            return y[0] if single else y

        _, u_t = self._get_transition_cached()
        u_2d = np.ascontiguousarray(u.reshape(b_sz * seq_len, self.input_dim))
        b_t_dt = self.B.T * self.dt
        bu_re = u_2d @ np.ascontiguousarray(b_t_dt.real)
        bu_im = u_2d @ np.ascontiguousarray(b_t_dt.imag)
        bu = (bu_re + 1j * bu_im).reshape(b_sz, seq_len, self.state_dim)

        h = np.zeros((b_sz, self.state_dim), dtype=np.complex128)
        h_all = np.empty((b_sz, seq_len, self.state_dim), dtype=np.complex128)
        for t in range(seq_len):
            h = h @ u_t + bu[:, t, :]
            h_all[:, t, :] = h

        h_2d = h_all.reshape(b_sz * seq_len, self.state_dim)
        c_t = self.C.T
        y_2d = np.ascontiguousarray(h_2d.real) @ np.ascontiguousarray(
            c_t.real
        ) - np.ascontiguousarray(h_2d.imag) @ np.ascontiguousarray(c_t.imag)
        y = y_2d.reshape(b_sz, seq_len, self.output_dim)
        return y[0] if single else y

    def forward_parallel(self, inputs: np.ndarray) -> np.ndarray:
        """Exact O(L log L) spectral FFT causal scan in the Hamiltonian eigenbasis."""
        u = np.asarray(inputs, dtype=np.float64)
        single = u.ndim == 2
        if single:
            u = u[None, :, :]
        if u.ndim != 3 or u.shape[2] != self.input_dim:
            raise ValidationError(
                f"Expected inputs shape (B, L, {self.input_dim}) or (L, {self.input_dim})."
            )
        if not np.all(np.isfinite(u)):
            raise ValidationError("inputs must contain only finite values.")
        b_sz, seq_len, _ = u.shape
        if seq_len == 0:
            y = np.empty((b_sz, 0, self.output_dim), dtype=np.float64)
            return y[0] if single else y

        b_re, b_im, c_re, c_im = self._get_eig_projections()
        n_fft, k_re_f, k_im_f = self._get_rfft_kernel(seq_len)

        if self.input_dim + self.output_dim <= 2 * self.state_dim:
            # Real-valued rfft on inputs -> real GEMM in frequency domain -> real irfft on outputs
            u_t = np.ascontiguousarray(u.swapaxes(1, 2))  # (B, in, L)
            u_f = np.fft.rfft(u_t, n=n_fft, axis=-1)  # (B, in, n_rfft)
            u_f_rv = u_f.view(np.float64)  # (B, in, 2*n_rfft)
            p_re = np.ascontiguousarray(b_re @ u_f_rv).view(np.complex128)  # (B, D, n_rfft)
            p_im = np.ascontiguousarray(b_im @ u_f_rv).view(np.complex128)  # (B, D, n_rfft)

            h_re_f = p_re * k_re_f[None, :, :] - p_im * k_im_f[None, :, :]
            h_im_f = p_re * k_im_f[None, :, :] + p_im * k_re_f[None, :, :]

            y_f_rv = c_re @ h_re_f.view(np.float64) - c_im @ h_im_f.view(np.float64)
            y_f = np.ascontiguousarray(y_f_rv).view(np.complex128)  # (B, out, n_rfft)
            y_t = np.fft.irfft(y_f, n=n_fft, axis=-1)[:, :, :seq_len]
            y = np.ascontiguousarray(y_t.swapaxes(1, 2))
            return y[0] if single else y

        # Time-domain projection path when input/output dims exceed 2 * state_dim
        u_2d = np.ascontiguousarray(u.reshape(b_sz * seq_len, self.input_dim))
        bu_re = (u_2d @ b_re.T).reshape(b_sz, seq_len, self.state_dim).swapaxes(1, 2)
        bu_im = (u_2d @ b_im.T).reshape(b_sz, seq_len, self.state_dim).swapaxes(1, 2)
        p_re = np.fft.rfft(np.ascontiguousarray(bu_re), n=n_fft, axis=-1)
        p_im = np.fft.rfft(np.ascontiguousarray(bu_im), n=n_fft, axis=-1)

        h_re_f = p_re * k_re_f[None, :, :] - p_im * k_im_f[None, :, :]
        h_im_f = p_re * k_im_f[None, :, :] + p_im * k_re_f[None, :, :]

        h_re = np.fft.irfft(h_re_f, n=n_fft, axis=-1)[:, :, :seq_len].swapaxes(1, 2)
        h_im = np.fft.irfft(h_im_f, n=n_fft, axis=-1)[:, :, :seq_len].swapaxes(1, 2)
        h_re_2d = np.ascontiguousarray(h_re).reshape(b_sz * seq_len, self.state_dim)
        h_im_2d = np.ascontiguousarray(h_im).reshape(b_sz * seq_len, self.state_dim)
        y = (h_re_2d @ c_re.T - h_im_2d @ c_im.T).reshape(b_sz, seq_len, self.output_dim)
        return y[0] if single else y
