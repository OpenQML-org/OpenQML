"""Trainable Projected Quantum Kernels (PQK), QKTA, and kernel generalization diagnostics."""

from __future__ import annotations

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
    Y = np.outer(y, y)
    if centered:
        K = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
        Y = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
    num = float(np.sum(K * Y))
    denom = float(np.sqrt(np.sum(K * K) * np.sum(Y * Y)) + eps_val)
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
        phi_x = self.features(X, weights=weights, bandwidth=bandwidth)
        phi_ref = (
            phi_x if X_ref is None else self.features(X_ref, weights=weights, bandwidth=bandwidth)
        )
        n_x, n_r = phi_x.shape[0], phi_ref.shape[0]
        if chunk_size is not None and (n_x > chunk_size or n_r > chunk_size):
            K = np.empty((n_x, n_r), dtype=np.float64)
            sq_x_all = np.sum(phi_x * phi_x, axis=1, keepdims=True)
            sq_r_all = np.sum(phi_ref * phi_ref, axis=1, keepdims=True).T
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
                    K[i0:i1, j0:j1] = np.exp(-0.5 * g * dist_sq)
        else:
            sq_x = np.sum(phi_x * phi_x, axis=1, keepdims=True)
            sq_r = np.sum(phi_ref * phi_ref, axis=1, keepdims=True).T
            dist_sq = np.maximum(sq_x + sq_r - 2.0 * (phi_x @ phi_ref.T), 0.0)
            K = np.exp(-0.5 * g * dist_sq)
        if X_ref is None:
            K = 0.5 * (K + K.T)
            np.fill_diagonal(K, 1.0)
        return K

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
        c_raw = _inv_softplus(self.bandwidth - 1e-4)
        g_raw = float(_inv_softplus(np.array([self.gamma - 1e-4]))[0])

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

        for step in range(1, steps + 1):
            w_cur = state_vec[:dim_w]
            c_raw_cur = state_vec[dim_w : dim_w + dim_c]
            g_raw_cur = state_vec[-1]
            c_cur = _softplus(c_raw_cur) + 1e-4
            g_cur = float(_softplus(np.array([g_raw_cur]))[0] + 1e-4)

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
        c_final = _softplus(state_vec[dim_w : dim_w + dim_c]) + 1e-4
        g_final = float(_softplus(np.array([state_vec[-1]]))[0] + 1e-4)
        K_final = self.gram(X_arr, weights=w_final, bandwidth=c_final, gamma=g_final)
        final_align = -qkta_loss(K_final, y_arr, centered=True)
        self.bandwidth = c_final.copy()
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

    def gram(
        self, X: np.ndarray, *, weights: Sequence[float] | np.ndarray | None = None
    ) -> np.ndarray:
        """Compute exact N x N PSD fidelity Gram matrix K_ij = |<psi(x_i)|psi(x_j)>|^2."""
        X_arr, w = self._prepare_inputs(X, weights)
        n = X_arr.shape[0]

        if self._mps_backend is not None:
            from ..compute.kernel import get_compute_kernel
            from ..sim._mps import _mps_inner_product, _routed, _two_site
            from ..sim.dense import _FIXED, _gate_matrix, _TensorOps

            n_q = self.circuit.num_qubits
            ops_helper = _TensorOps()
            states = []
            for i in range(n):
                bound = self.circuit.bind(self._binding(X_arr[i], w))
                order = list(range(n_q))
                sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n_q)]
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
                        sites[q] = get_compute_kernel().einsum("st,atb->asb", mat, sites[q])
                    else:
                        _two_site(sites, wires, mat, self.max_bond_dimension, None)
                # Restore canonical qubit ordering (0..n_q-1) so inner products align across samples
                if order != list(range(n_q)):
                    inv = {q: pos for pos, q in enumerate(order)}
                    for target_pos in range(n_q):
                        cur = inv[target_pos]
                        while cur > target_pos:
                            _two_site(
                                sites, (cur - 1, cur), _FIXED["swap"], self.max_bond_dimension, None
                            )
                            q_left, q_right = order[cur - 1], order[cur]
                            order[cur - 1], order[cur] = q_right, q_left
                            inv[q_left], inv[q_right] = cur, cur - 1
                            cur -= 1
                states.append(sites)
            K = np.ones((n, n), dtype=np.float64)
            for i in range(n):
                for j in range(i + 1, n):
                    ov = _mps_inner_product(states[i], states[j])
                    fid = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
                    K[i, j] = fid
                    K[j, i] = fid
            return K

        from ..sim.dense import statevector

        dim = 1 << self.circuit.num_qubits
        batch_states = np.empty((n, dim), dtype=np.complex128)
        for i in range(n):
            batch_states[i] = np.asarray(
                statevector(self.circuit, self._binding(X_arr[i], w)), dtype=np.complex128
            )
        batch_states = np.ascontiguousarray(batch_states, dtype=np.complex128)

        try:
            from ..sim import _cpu_kernels

            fn = getattr(_cpu_kernels, "state_overlap_gram", None)
        except ImportError:
            fn = None

        if fn is not None:
            overlap = np.empty((n, n), dtype=np.complex128)
            fn(batch_states, overlap, True)
        else:
            overlap = batch_states.conj() @ batch_states.T

        K = np.clip((overlap.real * overlap.real + overlap.imag * overlap.imag), 0.0, 1.0)
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
        return K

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

        from ..autodiff.adjoint import AdjointPlan, _tangent_forward

        Y = np.outer(y_arr, y_arr)
        Yc = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
        yc_norm = float(np.sqrt(np.sum(Yc * Yc)) + 1e-12)
        p_dim = len(self.weight_params)
        plan = AdjointPlan(
            self.circuit,
            (PauliString("I" * self.circuit.num_qubits),),
            self.weight_params,
        )
        eye_p = np.eye(p_dim, dtype=np.float64)
        dim = 1 << self.circuit.num_qubits

        w_cur = w.copy()
        m_adam = np.zeros(p_dim, dtype=np.float64)
        v_adam = np.zeros(p_dim, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: list[float] = []

        for step in range(1, steps_val + 1):
            states = np.empty((n, dim), dtype=np.complex128)
            dstates = np.empty((p_dim, n, dim), dtype=np.complex128)
            for i in range(n):
                row_bind = {
                    k: np.array([v], dtype=np.float64)
                    for k, v in self._binding(X_arr[i], w_cur).items()
                }
                for k_idx in range(p_dim):
                    st_i, dt_i = _tangent_forward(
                        plan.circuit, row_bind, plan._derivatives, eye_p[k_idx : k_idx + 1]
                    )
                    if k_idx == 0:
                        states[i] = st_i[0]
                    dstates[k_idx, i] = dt_i[0]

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
            # Symmetric W = dL_dK => dL/dtheta_k = 4 Re(sum_{i,j} W_{ij} * conj(ov_{ij}) * <d_k
            # psi_i | psi_j>)
            weighted_conj = dL_dK * ov.conj()
            grad = np.empty(p_dim, dtype=np.float64)
            for k_idx in range(p_dim):
                dov = dstates[k_idx].conj() @ states.T  # <d_k psi_i | psi_j>
                grad[k_idx] = 4.0 * float(np.sum((weighted_conj * dov).real))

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
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if (
            x_arr.ndim != 2
            or x_arr.shape[1] != len(self.feature_params)
            or not np.all(np.isfinite(x_arr))
        ):
            raise ValidationError(f"X must be finite 2D of shape (N, {len(self.feature_params)}).")
        w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_arr.shape[0] != len(self.weight_params) or not np.all(np.isfinite(w_arr)):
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

        from ..sim.dense import statevector as _sv

        dim = 1 << self.circuit.num_qubits
        eps = 1e-5
        inv_2eps = 0.5 / eps
        try:
            from ..sim import _cpu_kernels

            c_fs = getattr(_cpu_kernels, "fubini_study_gram", None)
        except Exception:
            c_fs = None
        for i in range(n):
            b = self._binding(x_arr[i], w_arr)
            psi = np.ascontiguousarray(_sv(self.circuit.bind(b)), dtype=np.complex128).reshape(dim)
            dpsi = np.empty((p, dim), dtype=np.complex128)
            for j, name in enumerate(self.weight_params):
                bp, bm = dict(b), dict(b)
                bp[name] = float(w_arr[j] + eps)
                bm[name] = float(w_arr[j] - eps)
                dpsi[j] = (
                    np.asarray(_sv(self.circuit.bind(bp)), dtype=np.complex128).reshape(dim)
                    - np.asarray(_sv(self.circuit.bind(bm)), dtype=np.complex128).reshape(dim)
                ) * inv_2eps
            if c_fs is not None:
                g_i = np.empty((p, p), dtype=np.float64)
                c_fs(psi, np.ascontiguousarray(dpsi), g_i, True)
            else:
                ov = dpsi @ psi.conj()
                g_i = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
            g_sum += g_i
        g_mean = g_sum / float(n)
        return 0.5 * (g_mean + g_mean.T)

    def gram(
        self,
        X: np.ndarray,
        X2: np.ndarray | None = None,
        *,
        weights: Sequence[float] | np.ndarray,
        natural: bool = False,
        qng_damping: float = 1e-2,
    ) -> np.ndarray:
        """Compute exact QNTK (or Fubini-Study preconditioned Natural QNTK) Gram matrix."""
        x1, w_arr = self._validate_inputs(X, weights)
        j1 = self.jacobian(x1, w_arr)
        j2 = j1 if X2 is None else self.jacobian(X2, w_arr)
        if not natural:
            k_mat = j1 @ j2.T
        else:
            g_fs = self._mean_fubini_study(x1, w_arr)
            reg = g_fs + float(qng_damping) * np.eye(len(self.weight_params), dtype=np.float64)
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
        x_tr, w_arr = self._validate_inputs(X_train, weights)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if y_tr.shape[0] != x_tr.shape[0] or not np.all(np.isfinite(y_tr)):
            raise ValidationError("y_train must be finite 1D matching X_train rows.")
        f0_tr, j_tr = self.forward_and_jacobian(x_tr, w_arr)
        f0_te, j_te = self.forward_and_jacobian(X_test, w_arr)
        if not natural:
            k_tr = j_tr @ j_tr.T
            k_te = j_te @ j_tr.T
        else:
            g_fs = self._mean_fubini_study(x_tr, w_arr)
            g_reg = g_fs + float(qng_damping) * np.eye(len(self.weight_params), dtype=np.float64)
            k_tr = j_tr @ np.linalg.solve(g_reg, j_tr.T)
            k_te = j_te @ np.linalg.solve(g_reg, j_tr.T)
        k_tr = 0.5 * (k_tr + k_tr.T)
        alpha = np.linalg.solve(
            k_tr + float(reg) * np.eye(x_tr.shape[0], dtype=np.float64), y_tr - f0_tr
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
