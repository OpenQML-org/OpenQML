"""Quantum-Classical Hybrid Sequence Models: Hamiltonian SSM (QSSM) & Gated Quantum Linear
Attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .._math import sigmoid as _sigmoid
from .._math import softplus as _softplus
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
    small = np.abs(z) < 1e-4
    z_safe = np.where(small, 1.0 + 0.0j, z)
    exact = np.expm1(z_safe) / z_safe
    taylor = 1.0 + 0.5 * z + (z * z) / 6.0 + (z * z * z) / 24.0
    return np.where(small, taylor, exact)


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

    def init_params(self, *, seed: int = 0) -> HamiltonianSSMParams:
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

        delta = _softplus(arr @ params.w_delta + params.b_delta)  # (B, L, S)
        omega = arr @ params.w_omega + params.b_omega  # (B, L, S)
        gamma = _softplus(arr @ params.w_gamma + params.b_gamma) + self.damping_floor  # (B, L, S)
        u_in = (arr @ params.w_b).astype(np.complex128)  # (B, L, S)

        h = np.zeros((bsz, self.d_state), dtype=np.complex128)
        outputs = np.empty((bsz, seq_len, self.d_model), dtype=np.float64)

        if self.discretization == "zoh_diag":
            lam = -1.0j * omega - gamma  # Re(lam) <= -damping_floor < 0
            z = delta * lam
            a_bar = np.exp(z)
            b_bar = delta * _phi1_complex(z) * u_in
            for t in range(seq_len):
                h = a_bar[:, t, :] * h + b_bar[:, t, :]
                outputs[:, t, :] = np.real(h @ params.w_c) + arr[:, t, :] * params.d_skip
        else:
            eye = np.eye(self.d_state, dtype=np.complex128)
            h_base = (
                np.zeros((self.d_state, self.d_state), dtype=np.complex128)
                if params.h_coupling is None
                else 0.5 * (params.h_coupling + params.h_coupling.conj().T)
            )
            for t in range(seq_len):
                for b in range(bsz):
                    dt = float(np.mean(delta[b, t, :]))
                    gen = 1.0j * (h_base + np.diag(omega[b, t])) + np.diag(gamma[b, t])
                    lhs = eye + 0.5 * dt * gen
                    rhs = eye - 0.5 * dt * gen
                    h[b] = np.linalg.solve(lhs, rhs @ h[b] + dt * u_in[b, t])
                outputs[:, t, :] = np.real(h @ params.w_c) + arr[:, t, :] * params.d_skip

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
        delta = _softplus(arr @ params.w_delta + params.b_delta)
        gamma = _softplus(arr @ params.w_gamma + params.b_gamma) + self.damping_floor
        if self.discretization == "cayley":
            bsz, seq_len, _ = arr.shape
            omega = arr @ params.w_omega + params.b_omega
            eye = np.eye(self.d_state, dtype=np.complex128)
            h_base = (
                np.zeros((self.d_state, self.d_state), dtype=np.complex128)
                if params.h_coupling is None
                else 0.5 * (params.h_coupling + params.h_coupling.conj().T)
            )
            max_sr = 0.0
            for t in range(seq_len):
                for b in range(bsz):
                    dt = float(np.mean(delta[b, t, :]))
                    gen = 1.0j * (h_base + np.diag(omega[b, t])) + np.diag(gamma[b, t])
                    lhs = eye + 0.5 * dt * gen
                    rhs = eye - 0.5 * dt * gen
                    a_bar = np.linalg.solve(lhs, rhs)
                    sr = float(np.max(np.abs(np.linalg.eigvals(a_bar))))
                    if sr > max_sr:
                        max_sr = sr
            return max_sr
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
        phi_q = self._positive_features(q)
        phi_k = self._positive_features(k)
        d_feat = phi_q.shape[-1]
        d_val = v.shape[-1]

        if decay_logits is None:
            decay = np.ones((bsz, seq_len), dtype=np.float64)
        else:
            d_arr = _as_finite_real_array(decay_logits, "decay_logits")
            if unbatched and d_arr.ndim == 1:
                d_arr = d_arr[None, :]
            if d_arr.shape != (bsz, seq_len):
                raise ValidationError(
                    f"decay_logits must have shape {(bsz, seq_len)}, got {d_arr.shape}."
                )
            decay = _sigmoid(d_arr)

        S = np.zeros((bsz, d_feat, d_val), dtype=np.float64)
        z = np.zeros((bsz, d_feat), dtype=np.float64)
        out = np.empty((bsz, seq_len, d_val), dtype=np.float64)

        for t in range(seq_len):
            g = decay[:, t]
            S = g[:, None, None] * S + np.einsum("bd,bv->bdv", phi_k[:, t, :], v[:, t, :])
            z = g[:, None] * z + phi_k[:, t, :]
            num = np.einsum("bd,bdv->bv", phi_q[:, t, :], S)
            den = np.einsum("bd,bd->b", phi_q[:, t, :], z) + self.eps
            out[:, t, :] = num / den[:, None]

        return out[0] if unbatched else out


def build_torch_hamiltonian_ssm(d_model: int, d_state: int, *, damping_floor: float = 1e-4):
    """Construct a PyTorch nn.Module implementing the dissipative Hamiltonian SSM."""
    d_model = _validate_int(d_model, "d_model", 1)
    d_state = _validate_int(d_state, "d_state", 1)
    damping_floor = _validate_real(damping_floor, "damping_floor", strictly_positive=True)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
            delta = F.softplus(self.proj_delta(x))
            omega = self.proj_omega(x)
            gamma = F.softplus(self.proj_gamma(x)) + self.damping_floor
            u_in = self.proj_b(x)

            # Real/imag recurrence for broad PyTorch autograd/compile compatibility
            decay = torch.exp(-delta * gamma)
            angle = -delta * omega
            a_re = decay * torch.cos(angle)
            a_im = decay * torch.sin(angle)

            # Stable (exp(z) - 1) / z where z = -delta*gamma - i*delta*omega
            z_re = -delta * gamma
            z_im = -delta * omega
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
            b_re = delta * phi_re * u_in
            b_im = delta * phi_im * u_in

            h_re = torch.zeros(bsz, self.d_state, dtype=x.dtype, device=x.device)
            h_im = torch.zeros(bsz, self.d_state, dtype=x.dtype, device=x.device)
            outs = []
            for t in range(seq_len):
                nh_re = a_re[:, t] * h_re - a_im[:, t] * h_im + b_re[:, t]
                nh_im = a_re[:, t] * h_im + a_im[:, t] * h_re + b_im[:, t]
                h_re, h_im = nh_re, nh_im
                outs.append(self.proj_c(h_re) + x[:, t] * self.d_skip)
            y = torch.stack(outs, dim=1)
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
        seed: int = 0,
    ) -> None:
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

    @property
    def transition_matrix(self) -> np.ndarray:
        """Exact unitary (or weakly damped) transition matrix U = exp((-damping - i*H)*dt)."""
        lam = np.exp((-self.damping - 1j * self._eigvals) * self.dt)
        return (self._eigvecs * lam[None, :]) @ self._eigvecs.conj().T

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
        B_sz, L, _ = u.shape
        U = self.transition_matrix
        h = np.zeros((B_sz, self.state_dim), dtype=np.complex128)
        y = np.empty((B_sz, L, self.output_dim), dtype=np.float64)
        bu = (u.astype(np.complex128) @ self.B.T) * self.dt  # (B, L, D)
        for t in range(L):
            h = h @ U.T + bu[:, t, :]
            y[:, t, :] = np.real(h @ self.C.T)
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
        B_sz, L, _ = u.shape
        # Project B and C into Hamiltonian eigenbasis: B_eig = V^H B, C_eig = C V
        B_eig = self._eigvecs.conj().T @ self.B  # (D, in)
        C_eig = self.C @ self._eigvecs  # (out, D)
        bu_eig = (u.astype(np.complex128) @ B_eig.T) * self.dt  # (B, L, D)

        np.exp((-self.damping - 1j * self._eigvals) * self.dt)  # (D,)
        ks = np.arange(L, dtype=np.float64)[:, None]  # (L, 1)
        kernel = np.exp((-self.damping - 1j * self._eigvals[None, :]) * self.dt * ks)  # (L, D)

        n_fft = 1 << (2 * L - 1).bit_length()
        K_f = np.fft.fft(kernel, n=n_fft, axis=0)  # (n_fft, D)
        U_f = np.fft.fft(bu_eig, n=n_fft, axis=1)  # (B, n_fft, D)
        h_eig = np.fft.ifft(U_f * K_f[None, :, :], axis=1)[:, :L, :]  # (B, L, D)
        y = np.real(h_eig @ C_eig.T)
        return y[0] if single else y
