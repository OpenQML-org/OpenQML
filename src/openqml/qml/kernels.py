"""Trainable Projected Quantum Kernels (PQK), QKTA, and kernel generalization diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._math import sigmoid as _sigmoid
from .._math import softplus as _softplus
from ..autodiff.adjoint import adjoint_vjp
from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import PauliString
from ..sim._mps import MPSBackend
from ..sim.dense import expectations
from ..sim.shadows import shadow_estimate


def _as_finite_real_array(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be a real numeric array (not bool or complex).")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real values.")
    return arr


def _validate_positive_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite strictly positive real number.")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValidationError(f"{name} must be a finite strictly positive real number.")
    return val


def _validate_nonneg_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite non-negative real number.")
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValidationError(f"{name} must be a finite non-negative real number.")
    return val


def _validate_int(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer >= {minimum}.")
    val = int(value)
    if val < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}.")
    return val


def _inv_softplus(y: np.ndarray) -> np.ndarray:
    y_safe = np.maximum(y, 1e-6)
    return np.where(y_safe > 30.0, y_safe, np.log(np.expm1(y_safe)))


def _bloch_observables(num_qubits: int) -> tuple[PauliString, ...]:
    obs: list[PauliString] = []
    for q in range(num_qubits):
        for axis in ("X", "Y", "Z"):
            chars = ["I"] * num_qubits
            chars[q] = axis
            obs.append(PauliString("".join(chars)))
    return tuple(obs)


def _batched_statevectors(
    circuit: Circuit,
    feature_params: tuple[str, ...],
    weight_params: tuple[str, ...],
    X_arr: np.ndarray,
    weights: np.ndarray,
    bandwidth: np.ndarray | None = None,
    *,
    max_chunk_bytes: int = 64 * 1024 * 1024,
) -> np.ndarray:
    """Evaluate pure statevectors for all rows of X_arr into a contiguous (N, 2^n) complex128
    matrix.
    """
    from ..sim.dense import statevector

    n_samples = int(X_arr.shape[0])
    dim = 1 << circuit.num_qubits
    if n_samples == 0:
        return np.empty((0, dim), dtype=np.complex128)

    circuit_params = set(circuit.parameters)
    active_feat = [(j, name) for j, name in enumerate(feature_params) if name in circuit_params]
    active_weight = [(j, name) for j, name in enumerate(weight_params) if name in circuit_params]

    if not active_feat:
        bind_scalar = {name: float(weights[j]) for j, name in active_weight}
        sv = np.asarray(statevector(circuit, bind_scalar, backend="numpy"), dtype=np.complex128)
        sv = sv.reshape(1, dim)
        return np.ascontiguousarray(np.broadcast_to(sv, (n_samples, dim)))

    X_scaled = X_arr if bandwidth is None else (X_arr * bandwidth[None, :])
    bytes_per_state = max(1, dim * 16)
    chunk_size = max(1, max_chunk_bytes // bytes_per_state)
    weight_bind = {name: float(weights[j]) for j, name in active_weight}

    if chunk_size >= n_samples:
        bindings: dict[str, Any] = dict(weight_bind)
        for j, name in active_feat:
            bindings[name] = np.ascontiguousarray(X_scaled[:, j], dtype=np.float64)
        mem_mb = max(256.0, (n_samples * bytes_per_state) / (1024.0 * 1024.0) * 4.0)
        sv = np.asarray(
            statevector(circuit, bindings, backend="numpy", max_memory_mb=mem_mb),
            dtype=np.complex128,
        )
        if sv.ndim == 1:
            sv = sv.reshape(1, dim)
        return np.ascontiguousarray(sv, dtype=np.complex128)

    out = np.empty((n_samples, dim), dtype=np.complex128)
    mem_mb = max(256.0, (chunk_size * bytes_per_state) / (1024.0 * 1024.0) * 4.0)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        bindings = dict(weight_bind)
        for j, name in active_feat:
            bindings[name] = np.ascontiguousarray(X_scaled[start:end, j], dtype=np.float64)
        sv_chunk = np.asarray(
            statevector(circuit, bindings, backend="numpy", max_memory_mb=mem_mb),
            dtype=np.complex128,
        )
        if sv_chunk.ndim == 1:
            sv_chunk = sv_chunk.reshape(1, dim)
        out[start:end] = sv_chunk
    return out


def _bloch_features_from_states(states: np.ndarray, num_qubits: int) -> np.ndarray:
    """Extract 1-body Bloch expectation vectors (<X_q>, <Y_q>, <Z_q>) for all N states."""
    n_samples = int(states.shape[0])
    feats = np.empty((n_samples, 3 * num_qubits), dtype=np.float64)
    if n_samples == 0 or num_qubits == 0:
        return feats
    re = np.ascontiguousarray(states.real, dtype=np.float64)
    im = np.ascontiguousarray(states.imag, dtype=np.float64)
    probs = re * re + im * im
    norm_sq = np.sum(probs, axis=1)
    for q in range(num_qubits):
        left = 1 << q
        right = 1 << (num_qubits - 1 - q)
        re_q = re.reshape(n_samples, left, 2, right)
        im_q = im.reshape(n_samples, left, 2, right)
        a_re, b_re = re_q[:, :, 0, :], re_q[:, :, 1, :]
        a_im, b_im = im_q[:, :, 0, :], im_q[:, :, 1, :]
        feats[:, 3 * q] = 2.0 * (
            np.einsum("nmk,nmk->n", a_re, b_re) + np.einsum("nmk,nmk->n", a_im, b_im)
        )
        feats[:, 3 * q + 1] = 2.0 * (
            np.einsum("nmk,nmk->n", a_re, b_im) - np.einsum("nmk,nmk->n", a_im, b_re)
        )
        p0 = np.sum(probs.reshape(n_samples, left, 2, right)[:, :, 0, :], axis=(1, 2))
        feats[:, 3 * q + 2] = 2.0 * p0 - norm_sq
    return feats


def _fidelity_gram_from_states(
    states_a: np.ndarray, states_b: np.ndarray | None = None
) -> np.ndarray:
    """Compute fidelity Gram matrix K_ij = |<psi_a_i | psi_b_j>|^2 via a single BLAS ZGEMM."""
    if states_b is None:
        overlap = states_a @ states_a.conj().T
        K = np.clip(overlap.real * overlap.real + overlap.imag * overlap.imag, 0.0, 1.0)
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
        return K
    overlap = states_a @ states_b.conj().T
    return np.clip(overlap.real * overlap.real + overlap.imag * overlap.imag, 0.0, 1.0)


def _rbf_gram_from_features(
    phi_x: np.ndarray,
    phi_ref: np.ndarray,
    gamma: float,
    *,
    symmetric: bool,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Compute K_ij = exp(-0.5 * gamma * ||phi_x_i - phi_ref_j||^2) via BLAS DGEMM."""
    n_x, n_r = phi_x.shape[0], phi_ref.shape[0]
    if chunk_size is not None and (n_x > chunk_size or n_r > chunk_size):
        K = np.empty((n_x, n_r), dtype=np.float64)
        sq_x_all = np.sum(phi_x * phi_x, axis=1, keepdims=True)
        sq_r_all = sq_x_all.T if symmetric else np.sum(phi_ref * phi_ref, axis=1, keepdims=True).T
        step = int(chunk_size)
        for i0 in range(0, n_x, step):
            i1 = min(i0 + step, n_x)
            px = phi_x[i0:i1]
            sx = sq_x_all[i0:i1]
            for j0 in range(0, n_r, step):
                j1 = min(j0 + step, n_r)
                pr = phi_ref[j0:j1]
                sr = sq_r_all[:, j0:j1]
                dist_sq = np.maximum(sx + sr - 2.0 * (px @ pr.T), 0.0)
                K[i0:i1, j0:j1] = np.exp(-0.5 * gamma * dist_sq)
    else:
        sq_x = np.sum(phi_x * phi_x, axis=1, keepdims=True)
        sq_r = sq_x.T if symmetric else np.sum(phi_ref * phi_ref, axis=1, keepdims=True).T
        dist_sq = np.maximum(sq_x + sq_r - 2.0 * (phi_x @ phi_ref.T), 0.0)
        K = np.exp(-0.5 * gamma * dist_sq)
    if symmetric:
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return K


@dataclass(frozen=True)
class KernelDiagnostics:
    """Generalization and kernel-separation diagnostics for a kernel matrix."""

    rkhs_complexity: float
    effective_rank: float
    geometric_difference: float | None
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    alignment: float


@dataclass(frozen=True)
class QKTAOptimizationResult:
    """Result of joint (theta, bandwidth, gamma) Quantum Kernel Target Alignment optimization."""

    weights: np.ndarray
    bandwidth: np.ndarray
    gamma: float
    alignment: float
    history: tuple[float, ...]
    gram: np.ndarray


def qkta_loss(
    gram: np.ndarray,
    targets: np.ndarray,
    *,
    centered: bool = True,
    eps: float = 1e-12,
) -> float:
    """Compute negative Quantum Kernel Target Alignment (-QKTA) for minimization.

    Centered QKTA (Hubregtsen et al., 2022):
        QKTA(K, y) = <K_c, Y_c>_F / (||K_c||_F ||Y_c||_F)
    where K_c = H K H, Y_c = H (y y^T) H, H = I - (1/N) 1 1^T.
    """
    eps_val = _validate_nonneg_real(eps, "eps")
    K = _as_finite_real_array(gram, "gram")
    y = _as_finite_real_array(targets, "targets").reshape(-1)
    if K.ndim != 2 or K.shape[0] < 1 or K.shape[0] != K.shape[1] or K.shape[0] != y.shape[0]:
        raise ValidationError("gram must be non-empty (N, N) and targets must have length N.")
    if centered:
        K = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
        y_eff = y - float(np.mean(y))
    else:
        y_eff = y
    num = float(y_eff @ (K @ y_eff))
    y_sq_norm = float(np.dot(y_eff, y_eff))
    denom = float(np.sqrt(float(np.sum(K * K))) * y_sq_norm + eps_val)
    if denom == 0.0:
        return 0.0
    return -num / denom


def kernel_diagnostics(
    gram_q: np.ndarray,
    targets: np.ndarray,
    *,
    gram_c: np.ndarray | None = None,
    ridge: float = 1e-3,
) -> KernelDiagnostics:
    """Compute RKHS model complexity s_K(N), effective rank d_eff, and geometric difference g_CQ.

    Follows Huang et al. (Nature Communications 2021) and Canatar et al. (TMLR 2023)
    using symmetric eigendecomposition in float64 with PSD eigenvalue clipping.
    """
    ridge = _validate_positive_real(ridge, "ridge")
    Kq = _as_finite_real_array(gram_q, "gram_q")
    y = _as_finite_real_array(targets, "targets").reshape(-1)
    if Kq.ndim != 2 or Kq.shape[0] < 1 or Kq.shape[0] != Kq.shape[1] or Kq.shape[0] != y.shape[0]:
        raise ValidationError("gram_q must be non-empty square (N, N) matching targets length.")
    Kq = 0.5 * (Kq + Kq.T)
    evals, evecs = np.linalg.eigh(Kq)
    clipped = np.maximum(evals, 0.0)
    # s_K(N) = y^T (K + lambda I)^{-1} K (K + lambda I)^{-1} y
    proj_y = evecs.T @ y
    denom = clipped + ridge
    s_k = float(np.sum((proj_y**2) * clipped / (denom**2)))
    d_eff = float(np.sum(clipped / denom))

    g_cq: float | None = None
    if gram_c is not None:
        Kc = _as_finite_real_array(gram_c, "gram_c")
        if Kc.shape != Kq.shape:
            raise ValidationError("gram_c must have the same shape as gram_q.")
        Kc = 0.5 * (Kc + Kc.T)
        ec, vc = np.linalg.eigh(Kc)
        ec_clipped = np.maximum(ec, 0.0)
        # g_CQ = sqrt(|| K_Q^{1/2} (K_C + lambda I)^{-1} K_Q^{1/2} ||_inf)
        kq_half = (evecs * np.sqrt(clipped)) @ evecs.T
        kc_inv = (vc * (1.0 / (ec_clipped + ridge))) @ vc.T
        mat = kq_half @ kc_inv @ kq_half
        mat = 0.5 * (mat + mat.T)
        top_eig = float(np.max(np.linalg.eigvalsh(mat)))
        g_cq = float(np.sqrt(max(top_eig, 0.0)))

    max_e = float(np.max(evals))
    min_e = float(np.min(evals))
    pos_min = float(np.min(clipped[clipped > 1e-12])) if np.any(clipped > 1e-12) else 1e-12
    cond = max_e / pos_min if pos_min > 0 else float("inf")
    align = -qkta_loss(Kq, y, centered=True)
    return KernelDiagnostics(
        rkhs_complexity=s_k,
        effective_rank=d_eff,
        geometric_difference=g_cq,
        min_eigenvalue=min_e,
        max_eigenvalue=max_e,
        condition_number=float(cond),
        alignment=float(align),
    )


class ProjectedQuantumKernel:
    """Trainable Projected Quantum Kernel (PQK) with O(N) Bloch feature extraction.

    Maps inputs x -> rho(c * x; theta) -> 1-body Bloch vectors r_j(x) in R^{3n}
    and evaluates the strictly positive-definite kernel:
        K(x, x') = exp(-(gamma / 2) * ||Phi(x) - Phi(x')||_2^2).

    Supports both exact expectation evaluation and classical-shadow estimation
    (via openqml.sim.shadows.shadow_estimate), plus O(N) adjoint-VJP training
    of (theta, bandwidth c, gamma) against centered QKTA.
    """

    def __init__(
        self,
        circuit: Circuit,
        feature_params: Sequence[str],
        weight_params: Sequence[str] = (),
        *,
        init_bandwidth: float | Sequence[float] | None = None,
        gamma: float = 1.0,
        use_shadows: bool = False,
        shadow_samples: int = 256,
        seed: int | None = None,
        backend: str = "dense",
        max_bond_dimension: int = 32,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if backend not in ("dense", "mps"):
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        self.circuit = circuit
        self.num_qubits = circuit.num_qubits
        self.feature_params = tuple(str(p) for p in feature_params)
        self.weight_params = tuple(str(p) for p in weight_params)
        if not self.feature_params:
            raise ValidationError("feature_params must be non-empty.")
        self.gamma = _validate_positive_real(gamma, "gamma")
        self.backend = str(backend)
        self.max_bond_dimension = _validate_int(max_bond_dimension, "max_bond_dimension", 1)
        self.use_shadows = bool(use_shadows)
        if self.use_shadows and self.backend == "mps":
            raise ValidationError("Classical shadows require backend='dense'.")
        self.shadow_samples = _validate_int(
            shadow_samples, "shadow_samples", 2 if self.use_shadows else 1
        )
        self.seed = None if seed is None else _validate_int(seed, "seed", 0)
        self._observables = _bloch_observables(self.num_qubits)
        self._mps_backend = (
            MPSBackend(max_bond_dimension=self.max_bond_dimension)
            if self.backend == "mps"
            else None
        )
        if init_bandwidth is None:
            default_c = 1.0 / np.sqrt(max(1, self.num_qubits))
            self.bandwidth = np.full(len(self.feature_params), default_c, dtype=np.float64)
        else:
            bw = _as_finite_real_array(init_bandwidth, "init_bandwidth")
            if np.any(bw <= 0.0):
                raise ValidationError("init_bandwidth must be strictly positive (> 0).")
            if bw.ndim == 0:
                self.bandwidth = np.full(len(self.feature_params), float(bw), dtype=np.float64)
            elif bw.shape == (len(self.feature_params),):
                self.bandwidth = bw.copy()
            else:
                raise ValidationError(
                    "init_bandwidth must be a scalar or match feature_params length."
                )

    def _binding(
        self, x_row: np.ndarray, weights: np.ndarray, bandwidth: np.ndarray
    ) -> dict[str, float]:
        scaled = x_row * bandwidth
        mapping: dict[str, float] = {}
        for name, val in zip(self.feature_params, scaled, strict=False):
            mapping[name] = float(val)
        for name, val in zip(self.weight_params, weights, strict=False):
            mapping[name] = float(val)
        return mapping

    def features(
        self,
        X: np.ndarray,
        weights: Sequence[float] | None = None,
        bandwidth: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Compute O(N) projected 1-body Bloch features Phi(X) of shape (N, 3 * n_qubits)."""
        X_arr = _as_finite_real_array(X, "X")
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_params):
            raise ValidationError(
                f"X must have shape (N, {len(self.feature_params)}), got {X_arr.shape}."
            )
        w = (
            np.zeros(len(self.weight_params), dtype=np.float64)
            if weights is None
            else _as_finite_real_array(weights, "weights").reshape(-1)
        )
        if w.shape[0] != len(self.weight_params):
            raise ValidationError("weights length must match weight_params.")
        bw = (
            self.bandwidth
            if bandwidth is None
            else _as_finite_real_array(bandwidth, "bandwidth").reshape(-1)
        )
        if bw.shape[0] != len(self.feature_params):
            raise ValidationError("bandwidth length must match feature_params.")

        if not self.use_shadows and self._mps_backend is None and not self.circuit.has_effects:
            states = _batched_statevectors(
                self.circuit, self.feature_params, self.weight_params, X_arr, w, bw
            )
            return _bloch_features_from_states(states, self.num_qubits)

        feats = np.empty((X_arr.shape[0], len(self._observables)), dtype=np.float64)
        for i in range(X_arr.shape[0]):
            bound = self.circuit.bind(self._binding(X_arr[i], w, bw))
            if self.use_shadows:
                s = None if self.seed is None else self.seed + i
                pilot = 0 if self.shadow_samples < 8 else min(128, self.shadow_samples // 4)
                res = shadow_estimate(
                    bound, self._observables, shots=self.shadow_samples, pilot_shots=pilot, seed=s
                )
                feats[i] = np.asarray(res.values, dtype=np.float64)
            elif self._mps_backend is not None:
                readout = self._mps_backend.readout(bound, self._observables)
                feats[i] = np.asarray(readout.values, dtype=np.float64).reshape(-1)
            else:
                feats[i] = np.asarray(expectations(bound, self._observables), dtype=np.float64)
        return feats

    def gram(
        self,
        X: np.ndarray,
        X_ref: np.ndarray | None = None,
        *,
        weights: Sequence[float] | None = None,
        bandwidth: Sequence[float] | None = None,
        gamma: float | None = None,
        chunk_size: int | None = None,
    ) -> np.ndarray:
        """Evaluate the Projected Quantum Kernel matrix K(X, X_ref)."""
        g = self.gamma if gamma is None else _validate_positive_real(gamma, "gamma")
        if chunk_size is not None:
            chunk_size = _validate_int(chunk_size, "chunk_size", 1)
        is_symmetric = X_ref is None or X_ref is X
        phi_x = self.features(X, weights=weights, bandwidth=bandwidth)
        phi_ref = (
            phi_x if is_symmetric else self.features(X_ref, weights=weights, bandwidth=bandwidth)
        )
        return _rbf_gram_from_features(
            phi_x, phi_ref, g, symmetric=is_symmetric, chunk_size=chunk_size
        )

    def optimize_alignment(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        init_weights: Sequence[float] | None = None,
        steps: int = 30,
        lr: float = 0.1,
        train_bandwidth: bool = True,
        train_gamma: bool = True,
    ) -> QKTAOptimizationResult:
        """Optimize (weights, bandwidth c, gamma) via O(N) adjoint VJP on centered QKTA."""
        if self.use_shadows:
            raise ValidationError("Exact adjoint QKTA optimization requires use_shadows=False.")
        steps = _validate_int(steps, "steps", 1)
        lr = _validate_positive_real(lr, "lr")
        X_arr = _as_finite_real_array(X, "X")
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_params):
            raise ValidationError(
                f"X must have shape (N, {len(self.feature_params)}), got {X_arr.shape}."
            )
        y_arr = _as_finite_real_array(y, "y").reshape(-1)
        n_samples = X_arr.shape[0]
        if n_samples < 1 or y_arr.shape[0] != n_samples:
            raise ValidationError("X and y must be non-empty with the same number of samples.")

        w = (
            np.zeros(len(self.weight_params), dtype=np.float64)
            if init_weights is None
            else _as_finite_real_array(init_weights, "init_weights").reshape(-1).copy()
        )
        if w.shape[0] != len(self.weight_params):
            raise ValidationError("init_weights length must match weight_params.")
        c_fixed = self.bandwidth.copy()
        g_fixed = float(self.gamma)
        c_raw = (
            _inv_softplus(self.bandwidth - 1e-4)
            if train_bandwidth
            else np.zeros(len(self.bandwidth), dtype=np.float64)
        )
        g_raw = float(_inv_softplus(np.array([self.gamma - 1e-4]))[0]) if train_gamma else 0.0

        Y = np.outer(y_arr, y_arr)
        Yc = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
        yc_norm = float(np.sqrt(np.sum(Yc * Yc)) + 1e-12)

        # Adam state
        dim_w = len(w)
        dim_c = len(c_raw)
        state_vec = np.concatenate([w, c_raw, np.array([g_raw])])
        m = np.zeros_like(state_vec)
        v = np.zeros_like(state_vec)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: list[float] = []

        all_param_names = self.feature_params + self.weight_params
        circuit_param_set = set(self.circuit.parameters)
        use_batched_adjoint = self._mps_backend is None and not self.circuit.has_effects
        active_feat_entries = [
            (j, name) for j, name in enumerate(self.feature_params) if name in circuit_param_set
        ]
        active_weight_entries = [
            (j, name) for j, name in enumerate(self.weight_params) if name in circuit_param_set
        ]
        active_param_names = tuple(name for _, name in active_feat_entries) + tuple(
            name for _, name in active_weight_entries
        )
        adjoint_plan = None
        if use_batched_adjoint and active_param_names:
            from ..autodiff.adjoint import AdjointPlan

            adjoint_plan = AdjointPlan(
                self.circuit, self._observables, parameters=active_param_names
            )

        for step in range(1, steps + 1):
            w_cur = state_vec[:dim_w]
            c_raw_cur = state_vec[dim_w : dim_w + dim_c]
            g_raw_cur = state_vec[-1]
            c_cur = (_softplus(c_raw_cur) + 1e-4) if train_bandwidth else c_fixed
            g_cur = float(_softplus(np.array([g_raw_cur]))[0] + 1e-4) if train_gamma else g_fixed

            phi = self.features(X_arr, weights=w_cur, bandwidth=c_cur)
            sq = np.sum(phi * phi, axis=1, keepdims=True)
            dist_sq = np.maximum(sq + sq.T - 2.0 * (phi @ phi.T), 0.0)
            K = np.exp(-0.5 * g_cur * dist_sq)

            Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
            kc_norm = float(np.sqrt(np.sum(Kc * Kc)) + 1e-12)
            dot_ky = float(np.sum(Kc * Yc))
            align = dot_ky / (kc_norm * yc_norm)
            history.append(float(align))

            # d(-align)/dK = -(Yc / (kc_norm * yc_norm) - align * Kc / (kc_norm^2))
            # Centering is self-adjoint, so dL/dK = H (dL/dKc) H.
            dL_dKc = -(Yc / (kc_norm * yc_norm) - (align / (kc_norm * kc_norm)) * Kc)
            dL_dK = (
                dL_dKc
                - dL_dKc.mean(axis=0, keepdims=True)
                - dL_dKc.mean(axis=1, keepdims=True)
                + dL_dKc.mean()
            )
            # K_ij = exp(-0.5 * gamma * ||phi_i - phi_j||^2)
            W_mat = dL_dK * K
            grad_g = float(-0.5 * np.sum(W_mat * dist_sq))
            # dL/d(phi_i) = -gamma * sum_j (W_ij + W_ji) * (phi_i - phi_j)
            W_sym = 0.5 * (W_mat + W_mat.T)
            row_sum = np.sum(W_sym, axis=1, keepdims=True)
            dL_dphi = -2.0 * g_cur * (row_sum * phi - W_sym @ phi)

            grad_w = np.zeros(dim_w, dtype=np.float64)
            grad_c = np.zeros(dim_c, dtype=np.float64)
            if use_batched_adjoint:
                if adjoint_plan is not None:
                    X_scaled = X_arr * c_cur[None, :]
                    batch_cols: dict[str, np.ndarray] = {}
                    for j, name in active_feat_entries:
                        batch_cols[name] = np.ascontiguousarray(X_scaled[:, j], dtype=np.float64)
                    for j, name in active_weight_entries:
                        batch_cols[name] = np.full(n_samples, float(w_cur[j]), dtype=np.float64)
                    vjp_batch = np.asarray(
                        adjoint_plan.vjp(batch_cols, dL_dphi, batch_size=n_samples),
                        dtype=np.float64,
                    )
                    n_active_f = len(active_feat_entries)
                    for col_idx, (feat_j, _) in enumerate(active_feat_entries):
                        grad_c[feat_j] = float(np.dot(vjp_batch[:, col_idx], X_arr[:, feat_j]))
                    for col_idx, (w_j, _) in enumerate(active_weight_entries):
                        grad_w[w_j] = float(np.sum(vjp_batch[:, n_active_f + col_idx]))
            else:
                if self._mps_backend is not None:
                    from ..sim._mps import mps_adjoint_vjp
                for i in range(n_samples):
                    mapping = self._binding(X_arr[i], w_cur, c_cur)
                    if self._mps_backend is not None:
                        _, vjp_arr, _, _ = mps_adjoint_vjp(
                            self.circuit,
                            self._observables,
                            mapping,
                            dL_dphi[i],
                            all_param_names,
                            max_bond_dimension=self.max_bond_dimension,
                        )
                    else:
                        cotangents = dL_dphi[i : i + 1]
                        vjp_arr = np.asarray(
                            adjoint_vjp(
                                self.circuit,
                                self._observables,
                                mapping,
                                cotangents,
                                parameters=all_param_names,
                            ),
                            dtype=np.float64,
                        ).reshape(-1)
                    n_feat = len(self.feature_params)
                    for j in range(n_feat):
                        grad_c[j] += float(vjp_arr[j]) * X_arr[i, j]
                    for j in range(len(self.weight_params)):
                        grad_w[j] += float(vjp_arr[n_feat + j])

            grad_c_raw = grad_c * _sigmoid(c_raw_cur) if train_bandwidth else np.zeros(dim_c)
            grad_g_raw = grad_g * float(_sigmoid(np.array([g_raw_cur]))[0]) if train_gamma else 0.0
            grad = np.concatenate([grad_w, grad_c_raw, np.array([grad_g_raw])])

            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            state_vec = state_vec - lr * m_hat / (np.sqrt(v_hat) + eps)

        w_final = state_vec[:dim_w]
        c_final = (
            (_softplus(state_vec[dim_w : dim_w + dim_c]) + 1e-4)
            if train_bandwidth
            else c_fixed.copy()
        )
        g_final = float(_softplus(np.array([state_vec[-1]]))[0] + 1e-4) if train_gamma else g_fixed
        K_final = self.gram(X_arr, weights=w_final, bandwidth=c_final, gamma=g_final)
        final_align = -qkta_loss(K_final, y_arr, centered=True)
        if train_bandwidth:
            self.bandwidth = c_final.copy()
        if train_gamma:
            self.gamma = g_final
        return QKTAOptimizationResult(
            weights=w_final,
            bandwidth=c_final,
            gamma=g_final,
            alignment=float(final_align),
            history=tuple(history),
            gram=K_final,
        )


class FidelityQuantumKernel:
    """Exact quantum state-fidelity kernel K(x_i, x_j) = |<psi(x_i; theta)|psi(x_j; theta)>|^2.

    Uses the compiled C99 half-FLOP OpenMP/Neumaier ``state_overlap_gram`` kernel on
    ``backend='dense'`` (with exact NumPy fallback) and exact MPS inner products on
    ``backend='mps'`` for large low-entanglement circuits.
    """

    def __init__(
        self,
        circuit: Circuit,
        feature_params: Sequence[str],
        weight_params: Sequence[str] = (),
        *,
        backend: str = "dense",
        max_bond_dimension: int = 32,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if backend not in {"dense", "mps"}:
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        self.circuit = circuit
        self.feature_params = tuple(str(p) for p in feature_params)
        self.weight_params = tuple(str(p) for p in weight_params)
        self.backend = str(backend)
        self.max_bond_dimension = _validate_int(max_bond_dimension, "max_bond_dimension", 1)
        if not self.feature_params:
            raise ValidationError("feature_params must be non-empty.")
        if set(self.feature_params) & set(self.weight_params):
            raise ValidationError("feature_params and weight_params must be disjoint.")
        self._mps_backend = (
            MPSBackend(max_bond_dimension=self.max_bond_dimension)
            if self.backend == "mps"
            else None
        )

    def _binding(self, x_row: np.ndarray, weights: np.ndarray) -> dict[str, float]:
        mapping: dict[str, float] = {}
        for j, name in enumerate(self.feature_params):
            mapping[name] = float(x_row[j])
        for j, name in enumerate(self.weight_params):
            mapping[name] = float(weights[j])
        return mapping

    def _prepare_inputs(self, X: np.ndarray, weights: Sequence[float] | np.ndarray | None):
        X_arr = _as_finite_real_array(X, "X")
        if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] != len(self.feature_params):
            raise ValidationError(
                f"X must have shape (N, {len(self.feature_params)}) with N >= 1; got {X_arr.shape}."
            )
        if weights is None:
            w = np.zeros(len(self.weight_params), dtype=np.float64)
        else:
            w = _as_finite_real_array(weights, "weights").reshape(-1)
            if w.shape[0] != len(self.weight_params):
                raise ValidationError(
                    f"Expected {len(self.weight_params)} weights; got {w.shape[0]}."
                )
        return X_arr, w

    def _mps_states(self, X_arr: np.ndarray, w: np.ndarray) -> list[list[np.ndarray]]:
        from ..sim._mps import _apply_1q_site, _move_center, _routed, _two_site
        from ..sim.dense import _FIXED, _gate_matrix, _TensorOps

        n_q = self.circuit.num_qubits
        ops_helper = _TensorOps()
        states: list[list[np.ndarray]] = []
        for i in range(X_arr.shape[0]):
            bound = self.circuit.bind(self._binding(X_arr[i], w))
            order = list(range(n_q))
            sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n_q)]
            center = 0
            for gate, wires in _routed(bound, order):
                mat = (
                    _FIXED["swap"]
                    if gate is None
                    else _gate_matrix(
                        gate.name,
                        tuple(v.evaluate({}) for v in gate.params),
                        ops_helper,
                        gate.matrix,
                    )
                )
                if len(wires) == 1:
                    q = wires[0]
                    sites[q] = _apply_1q_site(sites[q], mat, in_place=True)
                else:
                    left_w = min(wires)
                    if center != left_w:
                        _move_center(sites, center, left_w)
                        center = left_w
                    _two_site(sites, wires, mat, self.max_bond_dimension, None)
                    center = left_w + 1
            # Restore canonical qubit ordering (0..n_q-1) so inner products align across samples
            if order != list(range(n_q)):
                inv = {q: pos for pos, q in enumerate(order)}
                for target_pos in range(n_q):
                    cur = inv[target_pos]
                    while cur > target_pos:
                        left_w = cur - 1
                        if center != left_w:
                            _move_center(sites, center, left_w)
                            center = left_w
                        _two_site(
                            sites, (cur - 1, cur), _FIXED["swap"], self.max_bond_dimension, None
                        )
                        center = cur
                        q_left, q_right = order[cur - 1], order[cur]
                        order[cur - 1], order[cur] = q_right, q_left
                        inv[q_left], inv[q_right] = cur, cur - 1
                        cur -= 1
            norm = float(np.linalg.norm(sites[center]))
            if norm > 0.0 and not np.isclose(norm, 1.0, atol=1e-12):
                sites[center] = sites[center] / norm
            states.append(sites)
        return states

    def gram(
        self,
        X: np.ndarray,
        X_ref: np.ndarray | None = None,
        *,
        weights: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact fidelity Gram matrix K_ij = |<psi(x_i)|psi(x_ref_j)>|^2."""
        X_arr, w = self._prepare_inputs(X, weights)
        is_symmetric = X_ref is None or X_ref is X
        X_ref_arr = None if is_symmetric else self._prepare_inputs(X_ref, w)[0]

        if self._mps_backend is not None:
            from ..sim._mps import _mps_inner_product

            states_a = self._mps_states(X_arr, w)
            n = len(states_a)
            if is_symmetric:
                K = np.ones((n, n), dtype=np.float64)
                for i in range(n):
                    for j in range(i + 1, n):
                        ov = _mps_inner_product(states_a[i], states_a[j])
                        fid = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
                        K[i, j] = fid
                        K[j, i] = fid
                return K
            assert X_ref_arr is not None
            states_b = self._mps_states(X_ref_arr, w)
            m = len(states_b)
            K = np.empty((n, m), dtype=np.float64)
            for i in range(n):
                for j in range(m):
                    ov = _mps_inner_product(states_a[i], states_b[j])
                    K[i, j] = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
            return K

        states_a = _batched_statevectors(
            self.circuit, self.feature_params, self.weight_params, X_arr, w
        )
        if is_symmetric:
            return _fidelity_gram_from_states(states_a)
        assert X_ref_arr is not None
        states_b = _batched_statevectors(
            self.circuit, self.feature_params, self.weight_params, X_ref_arr, w
        )
        return _fidelity_gram_from_states(states_a, states_b)

    def diagnostics(
        self,
        X: np.ndarray,
        targets: np.ndarray,
        *,
        weights: Sequence[float] | np.ndarray | None = None,
        gram_c: np.ndarray | None = None,
        ridge: float = 1e-3,
    ) -> KernelDiagnostics:
        """Compute RKHS complexity, effective rank, QKTA alignment, and geometric difference."""
        K = self.gram(X, weights=weights)
        return kernel_diagnostics(K, targets, gram_c=gram_c, ridge=ridge)

    def optimize_alignment(
        self,
        X: np.ndarray,
        targets: np.ndarray,
        *,
        init_weights: Sequence[float] | np.ndarray | None = None,
        steps: int = 20,
        lr: float = 0.08,
    ) -> QKTAOptimizationResult:
        """Trainable quantum fidelity kernel via exact analytic QKTA gradients (zero finite-diff).

        Uses exact tangent state derivatives |d_k psi(x_i)> to compute:
            dK_{ij}/dtheta_k = 2 Re(<psi_j|psi_i> (<d_k psi_i|psi_j> + <psi_i|d_k psi_j>))
        and contracts directly against the centered QKTA gradient dL/dK.
        """
        if self._mps_backend is not None:
            raise ValidationError(
                "FidelityQuantumKernel.optimize_alignment requires backend='dense'."
            )
        if not self.weight_params:
            raise ValidationError(
                "FidelityQuantumKernel.optimize_alignment requires non-empty weight_params."
            )
        steps_val = _validate_int(steps, "steps", 1)
        lr_val = _validate_positive_real(lr, "lr")
        X_arr, w = self._prepare_inputs(X, init_weights)
        y_arr = _as_finite_real_array(targets, "targets").reshape(-1)
        n = X_arr.shape[0]
        if y_arr.shape[0] != n:
            raise ValidationError(f"targets length ({y_arr.shape[0]}) must match X rows ({n}).")

        from ..autodiff.adjoint import AdjointPlan, _forward, _reverse

        Y = np.outer(y_arr, y_arr)
        Yc = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
        yc_norm = float(np.sqrt(np.sum(Yc * Yc)) + 1e-12)
        p_dim = len(self.weight_params)
        plan = AdjointPlan(
            self.circuit,
            (PauliString("I" * self.circuit.num_qubits),),
            self.weight_params,
        )

        w_cur = w.copy()
        m_adam = np.zeros(p_dim, dtype=np.float64)
        v_adam = np.zeros(p_dim, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: list[float] = []

        circuit_param_set = set(self.circuit.parameters)
        active_feat = [
            (j, name) for j, name in enumerate(self.feature_params) if name in circuit_param_set
        ]
        active_weight = [
            (j, name) for j, name in enumerate(self.weight_params) if name in circuit_param_set
        ]
        feat_cols = {
            name: np.ascontiguousarray(X_arr[:, j], dtype=np.float64) for j, name in active_feat
        }

        for step in range(1, steps_val + 1):
            batch_bind = dict(feat_cols)
            for j, name in active_weight:
                batch_bind[name] = np.full(n, float(w_cur[j]), dtype=np.float64)

            states = np.ascontiguousarray(
                _forward(plan.circuit, batch_bind, n), dtype=np.complex128
            )
            ov = states.conj() @ states.T  # ov[i, j] = <psi_i | psi_j>
            K = np.clip(ov.real * ov.real + ov.imag * ov.imag, 0.0, 1.0)
            Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
            kc_norm = float(np.sqrt(np.sum(Kc * Kc)) + 1e-12)
            align = float(np.sum(Kc * Yc)) / (kc_norm * yc_norm)
            history.append(align)

            dL_dKc = -(Yc / (kc_norm * yc_norm) - (align / (kc_norm * kc_norm)) * Kc)
            dL_dK = (
                dL_dKc
                - dL_dKc.mean(axis=0, keepdims=True)
                - dL_dKc.mean(axis=1, keepdims=True)
                + dL_dKc.mean()
            )
            # Symmetric W = dL_dK => dL/dtheta_k = 4 Re(<d_k psi | m>) = 2 * sum_i _reverse(m_i)
            m_mat = np.ascontiguousarray((dL_dK * ov.conj()) @ states, dtype=np.complex128)
            rev = _reverse(plan.circuit, batch_bind, states.copy(), m_mat, plan._derivatives, p_dim)
            grad = 2.0 * np.sum(np.asarray(rev, dtype=np.float64), axis=0)

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1**step)
            v_hat = v_adam / (1.0 - beta2**step)
            w_cur = w_cur - lr_val * m_hat / (np.sqrt(v_hat) + eps)

        K_final = self.gram(X_arr, weights=w_cur)
        final_align = -qkta_loss(K_final, y_arr, centered=True)
        return QKTAOptimizationResult(
            weights=w_cur,
            bandwidth=np.ones(len(self.feature_params), dtype=np.float64),
            gamma=1.0,
            alignment=float(final_align),
            history=tuple(history),
            gram=K_final,
        )


class QuantumNeuralTangentKernel:
    """Exact Quantum Neural Tangent Kernel (QNTK) & Natural QNTK (Liu et al. PRL 2022).

    Computes the analytic parameter-tangent Gram matrix of a parameterized quantum model
        f_theta(x) = <0| U^dag(x, theta) O U(x, theta) |0>,
        Theta_QNTK(x_i, x_j) = grad_theta f_theta(x_i)^T grad_theta f_theta(x_j)
    and the Fubini-Study preconditioned Natural QNTK:
        Theta_NQNTK(x_i, x_j) = grad_theta f_theta(x_i)^T (g_FS + damping * I)^{-1} grad_theta
        f_theta(x_j)
    using exact O(1) reverse-mode adjoint gradients on both ``dense`` and ``mps`` backends,
    plus exact lazy-training analytical prediction ``lazy_predict``.
    """

    def __init__(
        self,
        circuit: Circuit,
        feature_params: Sequence[str],
        weight_params: Sequence[str],
        observable: Any,
        *,
        backend: str = "dense",
        max_bond_dimension: int = 32,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if backend not in {"dense", "mps"}:
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        self.circuit = circuit
        self.feature_params = tuple(str(p) for p in feature_params)
        self.weight_params = tuple(str(p) for p in weight_params)
        if not self.feature_params or not self.weight_params:
            raise ValidationError("feature_params and weight_params must both be non-empty.")
        self.observable = observable
        self.backend = backend
        self.max_bond_dimension = int(max_bond_dimension)

    def _validate_inputs(
        self, X: np.ndarray, weights: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x_arr = _as_finite_real_array(X, "X")
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] != len(self.feature_params):
            raise ValidationError(
                f"X must be finite 2D of shape (N >= 1, {len(self.feature_params)})."
            )
        w_arr = _as_finite_real_array(weights, "weights").reshape(-1)
        if w_arr.shape[0] != len(self.weight_params):
            raise ValidationError(f"weights must be finite 1D of length {len(self.weight_params)}.")
        return x_arr, w_arr

    def _binding(self, x_row: np.ndarray, w_arr: np.ndarray) -> dict[str, float]:
        b = {name: float(v) for name, v in zip(self.feature_params, x_row, strict=False)}
        for name, v in zip(self.weight_params, w_arr, strict=False):
            b[name] = float(v)
        return b

    def forward_and_jacobian(
        self, X: np.ndarray, weights: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact model predictions (N,) and weight Jacobian J (N, P) via reverse-mode
        adjoint.
        """
        x_arr, w_arr = self._validate_inputs(X, weights)
        n = x_arr.shape[0]
        p = len(self.weight_params)
        preds = np.empty(n, dtype=np.float64)
        jac = np.empty((n, p), dtype=np.float64)

        if self.backend == "mps":
            from ..sim._mps import mps_adjoint_vjp

            cot = np.array([1.0], dtype=np.float64)
            for i in range(n):
                val_i, grad_i, _, _ = mps_adjoint_vjp(
                    self.circuit,
                    (self.observable,),
                    self._binding(x_arr[i], w_arr),
                    cot,
                    self.weight_params,
                    max_bond_dimension=self.max_bond_dimension,
                )
                preds[i] = float(val_i[0])
                jac[i] = np.asarray(grad_i, dtype=np.float64)
            return preds, jac

        from ..autodiff.adjoint import AdjointPlan

        plan = AdjointPlan(self.circuit, (self.observable,), parameters=self.weight_params)
        cols: dict[str, np.ndarray] = {}
        for j, name in enumerate(self.feature_params):
            cols[name] = np.ascontiguousarray(x_arr[:, j], dtype=np.float64)
        for j, name in enumerate(self.weight_params):
            cols[name] = np.full(n, float(w_arr[j]), dtype=np.float64)
        preds = np.asarray(plan.expectations(cols, batch_size=n), dtype=np.float64)[:, 0]
        cot = np.ones((n, 1), dtype=np.float64)
        jac = np.asarray(plan.vjp(cols, cot, batch_size=n), dtype=np.float64)
        return preds, jac

    def jacobian(self, X: np.ndarray, weights: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute exact weight Jacobian J_{i, k} = d f(x_i; theta) / d theta_k of shape (N, P)."""
        _, jac = self.forward_and_jacobian(X, weights)
        return jac

    def _mean_fubini_study(self, x_arr: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
        n = x_arr.shape[0]
        p = len(self.weight_params)
        g_sum = np.zeros((p, p), dtype=np.float64)
        if self.backend == "mps":
            from ..sim._mps import mps_fubini_study_metric

            for i in range(n):
                g_sum += np.asarray(
                    mps_fubini_study_metric(
                        self.circuit,
                        self._binding(x_arr[i], w_arr),
                        self.weight_params,
                        max_bond_dimension=self.max_bond_dimension,
                    ),
                    dtype=np.float64,
                )
            g_mean = g_sum / float(n)
            return 0.5 * (g_mean + g_mean.T)

        dim = 1 << self.circuit.num_qubits
        eps = 1e-5
        inv_2eps = 0.5 / eps
        psi = _batched_statevectors(
            self.circuit, self.feature_params, self.weight_params, x_arr, w_arr
        )
        dpsi = np.empty((p, n, dim), dtype=np.complex128)
        for j in range(p):
            wp = w_arr.copy()
            wm = w_arr.copy()
            wp[j] += eps
            wm[j] -= eps
            sv_p = _batched_statevectors(
                self.circuit, self.feature_params, self.weight_params, x_arr, wp
            )
            sv_m = _batched_statevectors(
                self.circuit, self.feature_params, self.weight_params, x_arr, wm
            )
            dpsi[j] = (sv_p - sv_m) * inv_2eps
        # sum_i (<dpsi_{i,a}|dpsi_{i,b}> - <dpsi_{i,a}|psi_i><psi_i|dpsi_{i,b}>)
        dpsi_flat = dpsi.reshape(p, n * dim)
        inner_sum = dpsi_flat.conj() @ dpsi_flat.T
        ov = np.einsum("pnd,nd->np", dpsi, psi.conj())
        g_mean = np.real(inner_sum - (ov.conj().T @ ov)) / float(n)
        return 0.5 * (g_mean + g_mean.T)

    def gram(
        self,
        X: np.ndarray,
        X2: np.ndarray | None = None,
        *,
        weights: Sequence[float] | np.ndarray,
        natural: bool = False,
        qng_damping: float = 1e-2,
        metric_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact QNTK (or Fubini-Study preconditioned Natural QNTK) Gram matrix."""
        qng_damping_val = _validate_positive_real(qng_damping, "qng_damping")
        x1, w_arr = self._validate_inputs(X, weights)
        j1 = self.jacobian(x1, w_arr)
        if X2 is None:
            x2 = None
            j2 = j1
        else:
            x2, _ = self._validate_inputs(X2, w_arr)
            j2 = self.jacobian(x2, w_arr)
        if not natural:
            k_mat = j1 @ j2.T
        else:
            if metric_ref is not None:
                x_ref, _ = self._validate_inputs(metric_ref, w_arr)
            elif x2 is not None:
                x_ref = np.vstack([x1, x2])
            else:
                x_ref = x1
            g_fs = self._mean_fubini_study(x_ref, w_arr)
            reg = g_fs + qng_damping_val * np.eye(len(self.weight_params), dtype=np.float64)
            inv_j2t = np.linalg.solve(reg, j2.T)
            k_mat = j1 @ inv_j2t
        if X2 is None:
            k_mat = 0.5 * (k_mat + k_mat.T)
        return k_mat

    def lazy_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        *,
        weights: Sequence[float] | np.ndarray,
        reg: float = 1e-3,
        natural: bool = False,
        qng_damping: float = 1e-2,
    ) -> np.ndarray:
        "Analytical lazy-training QNN prediction f_inf(X_test) via QNTK kernel ridge regression."
        reg_val = _validate_positive_real(reg, "reg")
        qng_damping_val = _validate_positive_real(qng_damping, "qng_damping")
        x_tr, w_arr = self._validate_inputs(X_train, weights)
        y_tr = _as_finite_real_array(y_train, "y_train").reshape(-1)
        if y_tr.shape[0] != x_tr.shape[0]:
            raise ValidationError("y_train must be finite 1D matching X_train rows.")
        f0_tr, j_tr = self.forward_and_jacobian(x_tr, w_arr)
        f0_te, j_te = self.forward_and_jacobian(X_test, w_arr)
        if not natural:
            k_tr = j_tr @ j_tr.T
            k_te = j_te @ j_tr.T
        else:
            g_fs = self._mean_fubini_study(x_tr, w_arr)
            g_reg = g_fs + qng_damping_val * np.eye(len(self.weight_params), dtype=np.float64)
            k_tr = j_tr @ np.linalg.solve(g_reg, j_tr.T)
            k_te = j_te @ np.linalg.solve(g_reg, j_tr.T)
        k_tr = 0.5 * (k_tr + k_tr.T)
        alpha = np.linalg.solve(
            k_tr + reg_val * np.eye(x_tr.shape[0], dtype=np.float64), y_tr - f0_tr
        )
        return f0_te + k_te @ alpha


@dataclass(frozen=True)
class QuantumAdvantageReport:
    r"""Huang et al. (Nature Communications 2021) geometric-difference quantum advantage diagnostic.

    Quantifies whether a quantum kernel :math:`K_Q` can exhibit a genuine
    prediction-error separation over a classical kernel :math:`K_C` on a dataset:

    .. math::
        g(K_Q \| K_C) = \sqrt{\left\| \sqrt{K_Q}\,(K_C + \lambda I)^{-1}\,\sqrt{K_Q}
        \right\|_\infty},
        \qquad s_K(y) = y^T (K + \lambda I)^{-1} y.
    """

    geometric_difference: float
    sqrt_n_threshold: float
    effective_dim_quantum: float
    effective_dim_classical: float
    quantum_complexity_optimal: float
    classical_complexity_optimal: float
    optimal_separation_ratio: float
    optimal_labels: np.ndarray
    quantum_complexity_y: float | None
    classical_complexity_y: float | None
    empirical_separation_ratio: float | None
    regime: str


def quantum_advantage_diagnostic(
    K_quantum: np.ndarray,
    K_classical: np.ndarray,
    y: np.ndarray | Sequence[float] | None = None,
    *,
    reg: float = 1e-6,
) -> QuantumAdvantageReport:
    r"""Compute Huang et al. (2021) geometric difference and model complexity separation.

    Implements the exact spectral test of Huang et al., *Nature Communications*
    12, 2631 (2021) ("Power of data in quantum machine learning"):

    1. Symmetrizes and validates PSD Gram matrices :math:`K_Q, K_C \in \mathbb{R}^{N \times N}`.
    2. Computes the regularized geometric difference
       :math:`g(K_Q \| K_C) = \sqrt{\lambda_{\max}(\sqrt{K_Q}(K_C + \lambda I)^{-1}\sqrt{K_Q})}`.
    3. Extracts the worst-case separation label vector :math:`y^* = \sqrt{K_Q} v_{\max} /
    \|\sqrt{K_Q} v_{\max}\|_2`
       that maximizes :math:`s_{K_C}(y^*) / s_{K_Q}(y^*)`.
    4. Evaluates effective dimensions :math:`d_{\mathrm{eff}}(K) = \mathrm{tr}(K(K + \lambda
    I)^{-1})`
       and (when ``y`` is provided) empirical model complexities :math:`s_{K_Q}(y), s_{K_C}(y)`.
    """
    kq = _as_finite_real_array(K_quantum, "K_quantum")
    kc = _as_finite_real_array(K_classical, "K_classical")
    if kq.ndim != 2 or kq.shape[0] != kq.shape[1] or kq.shape[0] < 2:
        raise ValidationError("K_quantum must be a square (N, N) matrix with N >= 2.")
    if kc.shape != kq.shape:
        raise ValidationError(
            f"K_classical shape {kc.shape} must match K_quantum shape {kq.shape}."
        )
    lam = _validate_positive_real(reg, "reg")

    n = kq.shape[0]
    kq_sym = 0.5 * (kq + kq.T)
    kc_sym = 0.5 * (kc + kc.T)

    # Eigendecompose K_Q and K_C cleanly (clip tiny numerical negatives to 0)
    eig_q, vec_q = np.linalg.eigh(kq_sym)
    if float(np.min(eig_q)) < -1e-6 * max(1.0, float(np.max(np.abs(eig_q)))):
        raise ValidationError("K_quantum is significantly indefinite (minimum eigenvalue < -1e-6).")
    eig_q_pos = np.maximum(eig_q, 0.0)
    sqrt_kq = (vec_q * np.sqrt(eig_q_pos)) @ vec_q.T

    eig_c, vec_c = np.linalg.eigh(kc_sym)
    if float(np.min(eig_c)) < -1e-6 * max(1.0, float(np.max(np.abs(eig_c)))):
        raise ValidationError(
            "K_classical is significantly indefinite (minimum eigenvalue < -1e-6)."
        )
    eig_c_pos = np.maximum(eig_c, 0.0)
    inv_kc_reg = (vec_c * (1.0 / (eig_c_pos + lam))) @ vec_c.T
    inv_kq_reg = (vec_q * (1.0 / (eig_q_pos + lam))) @ vec_q.T

    # Geometric difference operator M = sqrt(K_Q) (K_C + lam I)^{-1} sqrt(K_Q)
    m_op = sqrt_kq @ inv_kc_reg @ sqrt_kq
    m_op = 0.5 * (m_op + m_op.T)
    m_eigs, m_vecs = np.linalg.eigh(m_op)
    top_eig = max(0.0, float(m_eigs[-1]))
    g_val = float(np.sqrt(top_eig))
    v_top = m_vecs[:, -1]

    y_star_raw = sqrt_kq @ v_top
    y_norm = float(np.linalg.norm(y_star_raw))
    if y_norm > 1e-15:
        y_star = y_star_raw / y_norm
    else:
        y_star = v_top / max(float(np.linalg.norm(v_top)), 1e-15)

    s_q_opt = float(y_star @ (inv_kq_reg @ y_star))
    s_c_opt = float(y_star @ (inv_kc_reg @ y_star))
    opt_ratio = float(s_c_opt / max(s_q_opt, 1e-15))

    deff_q = float(np.sum(eig_q_pos / (eig_q_pos + lam)))
    deff_c = float(np.sum(eig_c_pos / (eig_c_pos + lam)))
    sqrt_n = float(np.sqrt(n))

    s_q_y: float | None = None
    s_c_y: float | None = None
    emp_ratio: float | None = None
    if y is not None:
        y_arr = _as_finite_real_array(y, "y").reshape(-1)
        if y_arr.shape[0] != n:
            raise ValidationError(f"y length {y_arr.shape[0]} must match kernel size {n}.")
        y_u = y_arr / max(float(np.linalg.norm(y_arr)), 1e-15)
        s_q_y = float(y_u @ (inv_kq_reg @ y_u))
        s_c_y = float(y_u @ (inv_kc_reg @ y_u))
        emp_ratio = float(s_c_y / max(s_q_y, 1e-15))

    if g_val < 0.5 * sqrt_n:
        regime = "classical_sufficient"
    elif emp_ratio is not None and emp_ratio >= 2.0:
        regime = "empirical_quantum_advantage"
    elif g_val >= sqrt_n:
        regime = "potential_quantum_advantage"
    else:
        regime = "marginal_separation"

    return QuantumAdvantageReport(
        geometric_difference=g_val,
        sqrt_n_threshold=sqrt_n,
        effective_dim_quantum=deff_q,
        effective_dim_classical=deff_c,
        quantum_complexity_optimal=s_q_opt,
        classical_complexity_optimal=s_c_opt,
        optimal_separation_ratio=opt_ratio,
        optimal_labels=y_star,
        quantum_complexity_y=s_q_y,
        classical_complexity_y=s_c_y,
        empirical_separation_ratio=emp_ratio,
        regime=regime,
    )


__all__ = [
    "FidelityQuantumKernel",
    "KernelDiagnostics",
    "ProjectedQuantumKernel",
    "QuantumAdvantageReport",
    "QuantumNeuralTangentKernel",
    "QKTAOptimizationResult",
    "kernel_diagnostics",
    "qkta_loss",
    "quantum_advantage_diagnostic",
]


@dataclass(frozen=True)
class GeometricAlignmentReport:
    """Result of quantum-classical geometric kernel alignment and dominance gating."""

    geometric_difference: float
    quantum_kta: float
    classical_kta: float
    quantum_cv_r2: float
    classical_cv_r2: float
    best_gamma: float
    best_ridge_alpha: float
    quantum_activated: bool
    selected_kernel: str
    alpha_weights: np.ndarray


class QuantumGeometricKernelAligner:
    """Quantum-classical hybrid kernel ridge model with Huang-et-al. geometric dominance gating.

    Constructs an exponentially-concentration-free Projected Quantum Kernel (PQK) from
    single-qubit reduced density matrices, computes the exact geometric difference
    g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + reg*I)^{-1} sqrt(K_Q) ||_2) and centered
    Kernel-Target Alignment (KTA) against tuned classical RBF and linear kernels, and
    activates the quantum branch ONLY when g(K_C || K_Q) > 1 and cross-validated
    generalization strictly beats the classical baseline.
    """

    def __init__(
        self,
        circuit: Circuit,
        feature_params: Sequence[str],
        *,
        gamma_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
        ridge_grid: Sequence[float] = (1e-3, 1e-2, 1e-1),
        n_folds: int = 4,
    ) -> None:
        self.circuit = circuit
        self.feature_params = tuple(str(p) for p in feature_params)
        g_vals = tuple(float(g) for g in gamma_grid)
        r_vals = tuple(float(a) for a in ridge_grid)
        if any(not np.isfinite(g) or g <= 0.0 for g in g_vals):
            raise ValidationError("gamma_grid elements must be finite positive numbers.")
        if any(not np.isfinite(a) or a <= 0.0 for a in r_vals):
            raise ValidationError("ridge_grid elements must be finite positive numbers.")
        if not g_vals:
            raise ValidationError("gamma_grid must be non-empty.")
        if not r_vals:
            raise ValidationError("ridge_grid must be non-empty.")
        self.gamma_grid = g_vals
        self.ridge_grid = r_vals
        self.n_folds = _validate_int(n_folds, "n_folds", 2)
        self._pqk: ProjectedQuantumKernel | None = None
        self._X_train: np.ndarray | None = None
        self._phi_train: np.ndarray | None = None
        self._report: GeometricAlignmentReport | None = None
        self._classical_gamma: float = 1.0

    @staticmethod
    def _center_kernel(K: np.ndarray) -> np.ndarray:
        K.shape[0]
        row_mean = np.mean(K, axis=1, keepdims=True)
        col_mean = np.mean(K, axis=0, keepdims=True)
        return K - row_mean - col_mean + float(np.mean(K))

    @classmethod
    def _centered_kta(cls, K: np.ndarray, y: np.ndarray) -> float:
        yc = y - float(np.mean(y))
        Ky = np.outer(yc, yc)
        Kc = cls._center_kernel(K)
        denom = float(np.linalg.norm(Kc, "fro") * np.linalg.norm(Ky, "fro"))
        if denom <= 1e-15:
            return 0.0
        return float(np.sum(Kc * Ky) / denom)

    @staticmethod
    def _rbf_gram(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
        d2 = (
            np.sum(X1 * X1, axis=1, keepdims=True)
            + np.sum(X2 * X2, axis=1, keepdims=True).T
            - 2.0 * (X1 @ X2.T)
        )
        return np.exp(-float(gamma) * np.maximum(d2, 0.0))

    def _cv_ridge_r2(self, K: np.ndarray, y: np.ndarray, alpha: float) -> float:
        n = K.shape[0]
        k_folds = min(self.n_folds, n)
        preds = np.zeros(n, dtype=np.float64)
        for fold in range(k_folds):
            val_idx = np.arange(fold, n, k_folds)
            tr_idx = np.setdiff1d(np.arange(n), val_idx)
            K_tr = K[np.ix_(tr_idx, tr_idx)] + float(alpha) * np.eye(len(tr_idx))
            coef = np.linalg.solve(K_tr, y[tr_idx])
            preds[val_idx] = K[np.ix_(val_idx, tr_idx)] @ coef
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        if ss_tot <= 1e-15:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GeometricAlignmentReport:
        X_arr = _as_finite_real_array(X, "X")
        y_arr = _as_finite_real_array(y, "y").reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 4:
            raise ValidationError("X must have shape (N, D) with N >= 4 matching y.")

        # 1. Tune classical RBF baseline across gamma_grid x ridge_grid (single DGEMM for dist_sq)
        sq_x = np.sum(X_arr * X_arr, axis=1, keepdims=True)
        dist_sq_c = np.maximum(sq_x + sq_x.T - 2.0 * (X_arr @ X_arr.T), 0.0)
        best_c_r2 = float("-inf")
        best_c_K = None
        best_c_alpha = self.ridge_grid[0]
        best_c_gamma = self.gamma_grid[0]
        for gam in self.gamma_grid:
            Kc = np.exp(-float(gam) * dist_sq_c)
            for alp in self.ridge_grid:
                r2 = self._cv_ridge_r2(Kc, y_arr, alp)
                if best_c_K is None or r2 > best_c_r2:
                    best_c_r2 = r2
                    best_c_K = Kc
                    best_c_alpha = alp
                    best_c_gamma = gam

        # 2. Tune Projected Quantum Kernel across gamma_grid x ridge_grid (extract Bloch features
        # ONCE)
        base_pqk = ProjectedQuantumKernel(
            self.circuit, self.feature_params, gamma=self.gamma_grid[0]
        )
        phi_train = base_pqk.features(X_arr)
        sq_phi = np.sum(phi_train * phi_train, axis=1, keepdims=True)
        dist_sq_q = np.maximum(sq_phi + sq_phi.T - 2.0 * (phi_train @ phi_train.T), 0.0)
        best_q_r2 = float("-inf")
        best_q_K = None
        best_q_alpha = self.ridge_grid[0]
        best_q_gamma = self.gamma_grid[0]
        for gam in self.gamma_grid:
            Kq = np.exp(-0.5 * float(gam) * dist_sq_q)
            Kq = 0.5 * (Kq + Kq.T)
            np.fill_diagonal(Kq, 1.0)
            for alp in self.ridge_grid:
                r2 = self._cv_ridge_r2(Kq, y_arr, alp)
                if best_q_K is None or r2 > best_q_r2:
                    best_q_r2 = r2
                    best_q_K = Kq
                    best_q_alpha = alp
                    best_q_gamma = gam
        base_pqk.gamma = float(best_q_gamma)
        best_pqk = base_pqk

        assert best_c_K is not None and best_q_K is not None and best_pqk is not None
        diag = quantum_advantage_diagnostic(best_q_K, best_c_K, y_arr, reg=1e-4)
        g_cq = float(diag.geometric_difference)
        q_kta = self._centered_kta(best_q_K, y_arr)
        c_kta = self._centered_kta(best_c_K, y_arr)

        activate_q = (g_cq > 1.0) and (best_q_r2 > best_c_r2)
        chosen_K = best_q_K if activate_q else best_c_K
        chosen_alpha = best_q_alpha if activate_q else best_c_alpha
        coef = np.linalg.solve(chosen_K + chosen_alpha * np.eye(X_arr.shape[0]), y_arr)

        self._pqk = best_pqk
        self._X_train = X_arr.copy()
        self._phi_train = phi_train
        self._classical_gamma = best_c_gamma
        self._report = GeometricAlignmentReport(
            geometric_difference=g_cq,
            quantum_kta=q_kta,
            classical_kta=c_kta,
            quantum_cv_r2=float(best_q_r2),
            classical_cv_r2=float(best_c_r2),
            best_gamma=float(best_q_gamma if activate_q else best_c_gamma),
            best_ridge_alpha=float(chosen_alpha),
            quantum_activated=bool(activate_q),
            selected_kernel="projected_quantum" if activate_q else "classical_rbf",
            alpha_weights=coef,
        )
        return self._report

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        if self._report is None or self._X_train is None or self._pqk is None:
            raise ValidationError("Call fit(X, y) before predict(X_new).")
        X_q = _as_finite_real_array(X_new, "X_new")
        if X_q.ndim != 2 or X_q.shape[0] < 1 or X_q.shape[1] != self._X_train.shape[1]:
            raise ValidationError(
                f"X_new must be a 2D array of shape (M >= 1, {self._X_train.shape[1]}), "
                f"got {X_q.shape}."
            )
        if self._report.quantum_activated:
            if self._phi_train is not None:
                phi_q = self._pqk.features(X_q)
                K_cross = _rbf_gram_from_features(
                    phi_q, self._phi_train, self._pqk.gamma, symmetric=False
                )
            else:
                K_cross = self._pqk.gram(X_q, self._X_train)
        else:
            K_cross = self._rbf_gram(X_q, self._X_train, self._classical_gamma)
        return K_cross @ self._report.alpha_weights


class BuresWassersteinOTLayer:
    """Exact Quantum Bures-Wasserstein Optimal Transport & Sinkhorn Alignment Layer.

    Operates directly on positive semi-definite quantum density / covariance operators
    using the exact Bures-Wasserstein Riemannian metric:

    ``d_BW(rho, sigma)^2 = Tr(rho) + Tr(sigma) - 2 Tr((rho^{1/2} sigma rho^{1/2})^{1/2})``

    Provides:
    - Exact ``distance`` and ``fidelity`` (Uhlmann fidelity ``F(rho, sigma) = (Tr((rho^{1/2} sigma
    rho^{1/2})^{1/2}))^2``),
    - Exact analytical Euclidean gradient ``grad_rho d_BW^2(rho, sigma) = I - T_{rho->sigma}``
      and Monge optimal transport map ``T_{rho->sigma} = rho^{-1/2} (rho^{1/2} sigma
      rho^{1/2})^{1/2} rho^{-1/2}``
      (Bhatia, Jain & Lim, 2019),
    - Exponentially convergent Alvarez-Esteban et al. (2016) Bures-Wasserstein barycenter
      on the PSD / density-operator manifold,
    - Log-domain stabilized Sinkhorn-Knopp entropic optimal transport (``sinkhorn_ot``).
    """

    def __init__(self, reg_eps: float = 1e-9) -> None:
        self.reg_eps = float(reg_eps)

    @staticmethod
    def _spd_sqrt_and_invsqrt(
        mat: np.ndarray,
        eps: float = 1e-12,
        compute_inv: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        h = 0.5 * (mat + mat.conj().T)
        evals, evecs = np.linalg.eigh(h)
        evals_clipped = np.maximum(np.real(evals), eps)
        s = np.sqrt(evals_clipped)
        sqrt_m = (evecs * s[None, :]) @ evecs.conj().T
        if not compute_inv:
            return sqrt_m, None
        inv_s = np.zeros_like(s)
        np.divide(1.0, s, out=inv_s, where=s > 0.0)
        inv_sqrt_m = (evecs * inv_s[None, :]) @ evecs.conj().T
        return sqrt_m, inv_sqrt_m

    def monge_map_and_distance(
        self,
        rho: np.ndarray,
        sigma: np.ndarray,
    ) -> dict[str, Any]:
        """
        Compute Bures-Wasserstein distance, Uhlmann fidelity, Monge map T, and exact grad_rho
        d_BW^2.
        """
        r = np.asarray(rho, dtype=np.complex128)
        s = np.asarray(sigma, dtype=np.complex128)
        if r.ndim != 2 or r.shape != s.shape or r.shape[0] != r.shape[1]:
            raise ValidationError("rho and sigma must be square matrices of identical shape.")
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(s))):
            raise ValidationError("rho and sigma must contain only finite values.")
        r = 0.5 * (r + r.conj().T)
        s = 0.5 * (s + s.conj().T)
        if (
            float(np.min(np.linalg.eigvalsh(r))) < -1e-8
            or float(np.min(np.linalg.eigvalsh(s))) < -1e-8
        ):
            raise ValidationError("rho and sigma must be positive semidefinite.")
        r_sqrt, r_inv_sqrt = self._spd_sqrt_and_invsqrt(r, eps=self.reg_eps)
        inner = r_sqrt @ s @ r_sqrt
        inner = 0.5 * (inner + inner.conj().T)
        inner_sqrt, _ = self._spd_sqrt_and_invsqrt(inner, eps=0.0, compute_inv=False)
        tr_cross = float(np.real(np.trace(inner_sqrt)))
        tr_r = float(np.real(np.trace(r)))
        tr_s = float(np.real(np.trace(s)))
        d2 = max(0.0, tr_r + tr_s - 2.0 * tr_cross)
        monge_t = r_inv_sqrt @ inner_sqrt @ r_inv_sqrt
        monge_t = 0.5 * (monge_t + monge_t.conj().T)
        grad_rho = np.eye(r.shape[0], dtype=np.complex128) - monge_t
        return {
            "bures_wasserstein_distance": float(np.sqrt(d2)),
            "bures_wasserstein_sq": float(d2),
            "uhlmann_fidelity": float(tr_cross * tr_cross),
            "monge_map": monge_t,
            "grad_rho": grad_rho,
        }

    def barycenter(
        self,
        operators: Sequence[np.ndarray],
        weights: Sequence[float] | None = None,
        *,
        max_iter: int = 40,
        tol: float = 1e-10,
        preserve_trace: bool = False,
    ) -> np.ndarray:
        """Compute the Bures-Wasserstein barycenter of positive operators.

        With preserve_trace=True, constrain its trace to the weighted input
        trace. Use this option to obtain a density matrix from density matrices.
        """
        ops = []
        expected_dim = None
        for o in operators:
            arr = np.asarray(o, dtype=np.complex128)
            if (
                arr.ndim != 2
                or arr.shape[0] != arr.shape[1]
                or arr.shape[0] == 0
                or not np.all(np.isfinite(arr))
            ):
                raise ValidationError("Each operator must be a non-empty finite square matrix.")
            if expected_dim is None:
                expected_dim = arr.shape[0]
            elif arr.shape[0] != expected_dim:
                raise ValidationError(
                    "All operators must share the same dimension; "
                    f"expected {expected_dim}, got {arr.shape[0]}."
                )
            h = 0.5 * (arr + arr.conj().T)
            min_ev = float(np.min(np.linalg.eigvalsh(h)))
            if min_ev < -1e-9:
                raise ValidationError(
                    f"Each operator must be positive semidefinite; got min eigenvalue {min_ev:.3e}."
                )
            ops.append(h)
        m = len(ops)
        if m == 0:
            raise ValidationError("operators must be non-empty.")
        if weights is None:
            w = np.full(m, 1.0 / m, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.ndim != 1 or w.shape[0] != m or not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise ValidationError(
                    "weights must be a finite non-negative 1D array matching operators length."
                )
            total_w = float(np.sum(w))
            if total_w <= 0.0:
                raise ValidationError("weights must have a positive sum.")
            w = w / total_w

        bary = sum(float(wk) * ok for wk, ok in zip(w, ops, strict=True))
        target_trace = float(np.trace(bary).real)
        for _ in range(int(max_iter)):
            b_sqrt, b_inv_sqrt = self._spd_sqrt_and_invsqrt(bary, eps=self.reg_eps)
            acc = np.zeros_like(bary)
            for wk, ok in zip(w, ops, strict=True):
                inner = b_sqrt @ ok @ b_sqrt
                inner_sqrt, _ = self._spd_sqrt_and_invsqrt(inner, eps=0.0, compute_inv=False)
                acc += float(wk) * inner_sqrt
            b_next = b_inv_sqrt @ (acc @ acc) @ b_inv_sqrt
            b_next = 0.5 * (b_next + b_next.conj().T)
            if preserve_trace:
                tr = float(np.trace(b_next).real)
                if tr > 0:
                    b_next *= target_trace / tr
            diff = float(np.linalg.norm(b_next - bary, ord="fro"))
            bary = b_next
            if diff <= tol:
                break
        return bary

    @staticmethod
    def sinkhorn_ot(
        a: np.ndarray,
        b: np.ndarray,
        cost_matrix: np.ndarray,
        *,
        reg: float = 0.05,
        max_iter: int = 200,
        tol: float = 1e-9,
    ) -> tuple[float, np.ndarray]:
        """Log-domain stabilized Sinkhorn-Knopp entropic optimal transport."""
        reg_val = float(reg)
        if not math.isfinite(reg_val) or reg_val <= 0.0:
            raise ValidationError("reg must be finite and strictly positive.")
        pa = np.asarray(a, dtype=np.float64).reshape(-1)
        pb = np.asarray(b, dtype=np.float64).reshape(-1)
        c = np.asarray(cost_matrix, dtype=np.float64)
        if pa.size == 0 or pb.size == 0:
            raise ValidationError("a and b must be non-empty.")
        if not np.all(np.isfinite(pa)) or np.any(pa < 0.0) or float(np.sum(pa)) <= 0.0:
            raise ValidationError("a must be finite, non-negative, with strictly positive sum.")
        if not np.all(np.isfinite(pb)) or np.any(pb < 0.0) or float(np.sum(pb)) <= 0.0:
            raise ValidationError("b must be finite, non-negative, with strictly positive sum.")
        if c.ndim != 2 or c.shape != (pa.size, pb.size):
            raise ValidationError(
                f"cost_matrix must have shape ({pa.size}, {pb.size}), got {c.shape}."
            )
        if not np.all(np.isfinite(c)):
            raise ValidationError("cost_matrix must contain only finite values.")
        pa = pa / float(np.sum(pa))
        pb = pb / float(np.sum(pb))
        log_a = np.log(np.maximum(pa, 1e-300))
        log_b = np.log(np.maximum(pb, 1e-300))
        c_scale = float(np.max(np.abs(c)))
        eps_start = max(reg_val, c_scale if c_scale > 0.0 else reg_val)
        n_stages = (
            1
            if eps_start <= reg_val * 2.0
            else max(2, int(math.ceil(math.log(eps_start / reg_val) / math.log(2.5))))
        )
        eps_schedule = (
            [reg_val] if n_stages == 1 else list(np.geomspace(eps_start, reg_val, n_stages))
        )
        u = np.zeros_like(pa)
        v = np.zeros_like(pb)
        for s_idx, eps_cur in enumerate(eps_schedule):
            k_log = -c / eps_cur
            iters = int(max_iter) if s_idx == len(eps_schedule) - 1 else max(40, int(max_iter) // 2)
            for _ in range(iters):
                u_prev = u
                m_row = k_log + v[None, :] / eps_cur
                m_row_max = np.max(m_row, axis=1, keepdims=True)
                u = eps_cur * (
                    log_a - (m_row_max[:, 0] + np.log(np.sum(np.exp(m_row - m_row_max), axis=1)))
                )
                m_col = k_log + u[:, None] / eps_cur
                m_col_max = np.max(m_col, axis=0, keepdims=True)
                v = eps_cur * (
                    log_b - (m_col_max[0, :] + np.log(np.sum(np.exp(m_col - m_col_max), axis=0)))
                )
                if float(np.max(np.abs(u - u_prev))) < tol * eps_cur:
                    break
        plan = np.exp((u[:, None] - c + v[None, :]) / reg_val)
        ot_cost = float(np.sum(plan * c))
        return ot_cost, plan
