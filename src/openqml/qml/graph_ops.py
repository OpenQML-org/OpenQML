"""Continuous-Time Quantum Walk (CTQW) Graph Neural Operators, Spectral Diffusion &
Graph Circuits.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import integer


def _is_sparse_matrix(values) -> bool:
    if isinstance(values, np.ndarray):
        return False
    if hasattr(values, "tocsr") and hasattr(values, "shape"):
        import scipy.sparse as sp

        return bool(sp.issparse(values))
    return False


def _as_finite_real_array(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be a real numeric array (not bool or complex).")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real values.")
    return arr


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


def _normalize_edges(
    num_nodes: int,
    edges,
    weights=None,
    *,
    min_nodes: int = 1,
    allow_self_loops: bool = False,
    allow_negative_weights: bool = False,
    eps: float = 1e-12,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize graph edge lists into contiguous (u, v, w) NumPy arrays."""
    n = integer(num_nodes, "num_nodes", min_nodes)

    if (
        isinstance(edges, tuple)
        and len(edges) == 2
        and not (
            isinstance(edges[0], (int, np.integer)) and isinstance(edges[1], (int, np.integer))
        )
    ):
        u_raw = np.asarray(edges[0])
        v_raw = np.asarray(edges[1])
        if u_raw.ndim != 1 or v_raw.ndim != 1 or u_raw.shape[0] != v_raw.shape[0]:
            raise ValidationError("edges tuple (u, v) must contain two 1D arrays of equal length.")
        if u_raw.size > 0 and (
            u_raw.dtype == np.bool_
            or v_raw.dtype == np.bool_
            or u_raw.dtype.kind not in "iu"
            or v_raw.dtype.kind not in "iu"
        ):
            raise ValidationError("edges must contain integer node indices (not bool or float).")
        u = np.ascontiguousarray(u_raw, dtype=np.int64)
        v = np.ascontiguousarray(v_raw, dtype=np.int64)
    else:
        raw = np.asarray(edges)
        if raw.size == 0:
            if raw.ndim == 2 and raw.shape[1] != 2:
                raise ValidationError("edges must have shape (E, 2).")
            u = np.empty(0, dtype=np.int64)
            v = np.empty(0, dtype=np.int64)
        else:
            if raw.ndim != 2 or raw.shape[1] != 2:
                raise ValidationError(f"edges must have shape (E, 2), got {raw.shape}.")
            if raw.dtype == np.bool_ or raw.dtype.kind not in "iu":
                raise ValidationError(
                    "edges must contain integer node indices (not bool or float)."
                )
            u = np.ascontiguousarray(raw[:, 0], dtype=np.int64)
            v = np.ascontiguousarray(raw[:, 1], dtype=np.int64)

    m = u.shape[0]
    if m > 0:
        if int(u.min()) < 0 or int(v.min()) < 0 or int(u.max()) >= n or int(v.max()) >= n:
            raise ValidationError(f"edge indices must be in [0, {n - 1}].")
        if not allow_self_loops and np.any(u == v):
            raise ValidationError("self-loop edges (u == v) are not allowed.")

    if weights is None:
        w = np.ones(m, dtype=np.float64)
    else:
        w_arr = _as_finite_real_array(weights, "weights").reshape(-1)
        if w_arr.shape[0] != m:
            raise ValidationError(f"weights must have length {m}, got {w_arr.shape[0]}.")
        if not allow_negative_weights and m > 0:
            if float(w_arr.min()) < -eps:
                raise ValidationError("weights must be non-negative.")
            w_arr = np.maximum(w_arr, 0.0)
        w = np.ascontiguousarray(w_arr, dtype=np.float64)

    return n, u, v, w


def _build_l_tilde_csr_from_sparse(adj_sparse, *, eps: float = 1e-12):
    """Build rescaled normalized Laplacian L_tilde = -D^{-1/2} A D^{-1/2} -
    diag(isolated) in CSR.
    """
    import scipy.sparse as sp

    if (
        adj_sparse.ndim != 2
        or adj_sparse.shape[0] != adj_sparse.shape[1]
        or adj_sparse.shape[0] < 2
    ):
        raise ValidationError("adjacency must be a square matrix of size >= 2.")
    raw_dtype = np.dtype(adj_sparse.dtype)
    if raw_dtype == np.bool_ or raw_dtype.kind not in "iuf":
        raise ValidationError("adjacency must be a real numeric matrix (not bool or complex).")

    csr = adj_sparse.tocsr().astype(np.float64, copy=False)
    if csr.nnz > 0 and not np.all(np.isfinite(csr.data)):
        raise ValidationError("adjacency must contain only finite real values.")

    # Symmetrize in O(nnz)
    sym = (0.5 * (csr + csr.T)).tocsr()
    if sym.nnz > 0:
        if float(sym.data.min()) < -eps:
            raise ValidationError("adjacency must be non-negative.")
        np.maximum(sym.data, 0.0, out=sym.data)
        sym.eliminate_zeros()

    n = int(sym.shape[0])
    deg = np.asarray(sym.sum(axis=1), dtype=np.float64).ravel()
    isolated = deg <= eps
    inv_sqrt_deg = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, eps)))

    if sym.nnz > 0:
        row_idx = np.repeat(np.arange(n, dtype=np.int32), np.diff(sym.indptr))
        norm_data = -(sym.data * inv_sqrt_deg[row_idx] * inv_sqrt_deg[sym.indices])
        l_tilde = sp.csr_matrix(
            (norm_data, sym.indices.copy(), sym.indptr.copy()),
            shape=(n, n),
            dtype=np.float64,
        )
    else:
        l_tilde = sp.csr_matrix((n, n), dtype=np.float64)

    if np.any(isolated):
        iso_idx = np.flatnonzero(isolated)
        iso_diag = sp.csr_matrix(
            (-np.ones(iso_idx.size, dtype=np.float64), (iso_idx, iso_idx)),
            shape=(n, n),
            dtype=np.float64,
        )
        l_tilde = (l_tilde + iso_diag).tocsr()

    return l_tilde, n


@dataclass(frozen=True)
class LaplacianSpectrum:
    """Cached real-symmetric eigendecomposition of the normalized graph Laplacian L_sym."""

    eigenvalues: np.ndarray  # (N,) float64 in [0, 2]
    eigenvectors: np.ndarray  # (N, N) float64 orthonormal columns V
    degrees: np.ndarray  # (N,) float64
    isolated_mask: np.ndarray  # (N,) bool
    fingerprint: str


class QuantumGraphOperator:
    """Continuous-Time Quantum Walk (CTQW) spectral graph operator.

    Given symmetric non-negative adjacency A, forms the normalized Laplacian
        L_sym = diag(m) - D^{-1/2} A D^{-1/2} = V Lambda V^T
    (keeping isolated nodes at zero phase drift), caches its eigendecomposition,
    and computes doubly-stochastic multi-scale quantum walk transition kernels:
        U(t) = exp(-i t L_sym) = C(t) + i S(t),    P_{ij}(t) = C_{ij}(t)^2 + S_{ij}(t)^2
    plus spectral graph message-passing and exact NumPy VJP with respect to (x, times, weights).
    """

    def __init__(
        self,
        adjacency: np.ndarray,
        *,
        zero_diagonal: bool = True,
        eps: float = 1e-12,
    ) -> None:
        self._zero_diagonal = bool(zero_diagonal)
        self._eps = _validate_real(eps, "eps", strictly_positive=True)
        self._spectrum_cache: LaplacianSpectrum | None = None
        self.update_adjacency(adjacency)

    def update_adjacency(self, adjacency: np.ndarray) -> None:
        if _is_sparse_matrix(adjacency):
            raw_dtype = np.dtype(adjacency.dtype)
            if raw_dtype == np.bool_ or raw_dtype.kind not in "iuf":
                raise ValidationError(
                    "adjacency must be a real numeric array (not bool or complex)."
                )
            adjacency = adjacency.toarray()
        A = _as_finite_real_array(adjacency, "adjacency")
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
            raise ValidationError("adjacency must be a non-empty square (N, N) matrix.")
        A = 0.5 * (A + A.T)
        if float(np.min(A)) < -self._eps:
            raise ValidationError("adjacency must be non-negative.")
        np.maximum(A, 0.0, out=A)
        if self._zero_diagonal:
            np.fill_diagonal(A, 0.0)
        self._adj = A
        self._spectrum_cache = None

    @classmethod
    def from_correlation(
        cls,
        corr: np.ndarray,
        *,
        method: Literal["rbf", "power"] = "rbf",
        sigma: float = 0.5,
        beta: float = 1.0,
        threshold: float = 0.0,
    ) -> QuantumGraphOperator:
        """Construct a financial correlation-network QuantumGraphOperator from correlation matrix
        R.
        """
        R = _as_finite_real_array(corr, "corr")
        if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 1:
            raise ValidationError("corr must be a non-empty square (N, N) correlation matrix.")
        R = np.clip(0.5 * (R + R.T), -1.0, 1.0)
        if method == "rbf":
            sigma = _validate_real(sigma, "sigma", strictly_positive=True)
            dist_sq = 0.5 * np.maximum(1.0 - R, 0.0)
            A = np.exp(-dist_sq / (2.0 * sigma * sigma))
        elif method == "power":
            beta = _validate_real(beta, "beta")
            threshold = _validate_real(threshold, "threshold")
            abs_r = np.abs(R)
            mask = abs_r >= threshold
            if beta < 0.0 and np.any(mask & (abs_r == 0.0)):
                raise ValidationError(
                    "beta < 0 requires strictly positive correlations above threshold."
                )
            if beta == 0.0:
                A = np.where(mask, 1.0, 0.0)
            else:
                positive = mask & (abs_r > 0.0)
                safe_r = np.where(positive, abs_r, 1.0)
                A = np.where(positive, np.power(safe_r, beta), 0.0)
        else:
            raise ValidationError("method must be 'rbf' or 'power'.")
        np.fill_diagonal(A, 0.0)
        return cls(A, zero_diagonal=True)

    @property
    def num_nodes(self) -> int:
        return int(self._adj.shape[0])

    @property
    def spectrum(self) -> LaplacianSpectrum:
        if self._spectrum_cache is not None:
            return self._spectrum_cache
        A = self._adj
        n = A.shape[0]
        deg = np.sum(A, axis=1)
        isolated = deg <= self._eps
        inv_sqrt_d = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, self._eps)))
        L_sym = -(inv_sqrt_d[:, None] * A)
        L_sym *= inv_sqrt_d[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        L_sym.flat[:: n + 1] += (~isolated).astype(np.float64)
        evals, evecs = np.linalg.eigh(L_sym)
        np.clip(evals, 0.0, 2.0, out=evals)
        fp = hashlib.sha256(A.tobytes()).hexdigest()[:16]
        self._spectrum_cache = LaplacianSpectrum(
            eigenvalues=evals,
            eigenvectors=evecs,
            degrees=deg,
            isolated_mask=isolated,
            fingerprint=fp,
        )
        return self._spectrum_cache

    def _cs_matrices(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        spec = self.spectrum
        V = spec.eigenvectors
        lam = spec.eigenvalues
        theta = np.remainder(float(t) * lam, 2.0 * math.pi)
        Vt = V.T
        C = (V * np.cos(theta)[None, :]) @ Vt
        S = -(V * np.sin(theta)[None, :]) @ Vt
        return C, S

    def propagator(self, times: float | np.ndarray) -> np.ndarray:
        """Compute CTQW unitary U(t) = exp(-i t L_sym) for scalar or 1D times."""
        t_arr = _as_finite_real_array(times, "times")
        scalar = t_arr.ndim == 0
        t_vec = t_arr.reshape(-1)
        s_count = t_vec.shape[0]
        n = self.num_nodes
        if s_count == 0:
            return np.empty((0, n, n), dtype=np.complex128)
        spec = self.spectrum
        V = spec.eigenvectors
        Vt = V.T
        lam = spec.eigenvalues
        thetas = np.remainder(t_vec[:, None] * lam[None, :], 2.0 * math.pi)
        cos_th = np.cos(thetas)
        sin_th = np.sin(thetas)
        if scalar:
            C = (V * cos_th[0][None, :]) @ Vt
            S = -(V * sin_th[0][None, :]) @ Vt
            out = np.empty((n, n), dtype=np.complex128)
            out.real = C
            out.imag = S
            return out
        out = np.empty((s_count, n, n), dtype=np.complex128)
        for s in range(s_count):
            out[s].real = (V * cos_th[s][None, :]) @ Vt
            out[s].imag = -(V * sin_th[s][None, :]) @ Vt
        return out

    def transition_kernel(
        self,
        times: float | np.ndarray,
        *,
        return_jacobian: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute doubly-stochastic CTQW transition kernel P(t) = |U(t)|^2 and optional dP/dt."""
        t_arr = _as_finite_real_array(times, "times")
        scalar = t_arr.ndim == 0
        t_vec = t_arr.reshape(-1)
        s_count = t_vec.shape[0]
        n = self.num_nodes
        if s_count == 0:
            empty = np.empty((0, n, n), dtype=np.float64)
            return (empty, empty.copy()) if return_jacobian else empty
        spec = self.spectrum
        V = spec.eigenvectors
        Vt = V.T
        lam = spec.eigenvalues
        thetas = np.remainder(t_vec[:, None] * lam[None, :], 2.0 * math.pi)
        cos_th = np.cos(thetas)
        sin_th = np.sin(thetas)
        P_out = np.empty((s_count, n, n), dtype=np.float64)
        dP_out = np.empty((s_count, n, n), dtype=np.float64) if return_jacobian else None
        for s in range(s_count):
            c_s = cos_th[s]
            s_s = sin_th[s]
            C = (V * c_s[None, :]) @ Vt
            S = -(V * s_s[None, :]) @ Vt
            P_s = np.square(C)
            P_s += np.square(S)
            P_out[s] = P_s
            if return_jacobian:
                dC = -(V * (lam * s_s)[None, :]) @ Vt
                dS = -(V * (lam * c_s)[None, :]) @ Vt
                dP_s = C * dC
                dP_s += S * dS
                dP_s *= 2.0
                dP_out[s] = dP_s
        P_res = P_out[0] if scalar else P_out
        if not return_jacobian:
            return P_res
        dP_res = dP_out[0] if scalar else dP_out
        return P_res, dP_res

    def message_pass(
        self,
        x: np.ndarray,
        times: np.ndarray,
        weights: np.ndarray,
        *,
        bias: np.ndarray | None = None,
        residual_weight: np.ndarray | None = None,
        activation: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Multi-scale CTQW spectral graph message passing: H = act(sum_s P(t_s) X W_s + X W_res +
        b).
        """
        X = _as_finite_real_array(x, "x")
        unbatched = X.ndim == 2
        if unbatched:
            X = X[None, :, :]
        if X.ndim != 3 or X.shape[1] != self.num_nodes:
            raise ValidationError(
                f"x must have shape (N, F_in) or (B, N, F_in) with N={self.num_nodes}"
                f", got {X.shape}."
            )
        t_vec = _as_finite_real_array(times, "times").reshape(-1)
        W = _as_finite_real_array(weights, "weights")
        B, N, F_in = X.shape
        if W.ndim != 3 or W.shape[0] != t_vec.shape[0] or W.shape[1] != F_in:
            raise ValidationError(
                f"weights must have shape ({t_vec.shape[0]}, {F_in}, F_out), got {W.shape}."
            )
        F_out = W.shape[2]
        P = self.transition_kernel(t_vec)  # (S, N, N)
        out = np.zeros((B, N, F_out), dtype=np.float64)
        X_2d = X.reshape(B * N, F_in) if (F_out <= F_in or residual_weight is not None) else None
        if F_out <= F_in:
            for s in range(t_vec.shape[0]):
                XW = (X_2d @ W[s]).reshape(B, N, F_out)
                out += np.matmul(P[s], XW)
        else:
            for s in range(t_vec.shape[0]):
                PX = np.matmul(P[s], X)
                out += (PX.reshape(B * N, F_in) @ W[s]).reshape(B, N, F_out)
        if residual_weight is not None:
            res_w = _as_finite_real_array(residual_weight, "residual_weight")
            if res_w.shape != (F_in, F_out):
                raise ValidationError(
                    f"residual_weight must have shape {(F_in, F_out)}, got {res_w.shape}."
                )
            out += (X_2d @ res_w).reshape(B, N, F_out)
        if bias is not None:
            b_arr = _as_finite_real_array(bias, "bias").reshape(-1)
            if b_arr.shape != (F_out,):
                raise ValidationError(f"bias must have length {F_out}, got {b_arr.shape[0]}.")
            out += b_arr.reshape(1, 1, -1)
        if activation is not None:
            out = activation(out)
        return out[0] if unbatched else out

    def message_pass_vjp(
        self,
        grad_out: np.ndarray,
        x: np.ndarray,
        times: np.ndarray,
        weights: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Exact analytical VJP for linear multi-scale CTQW message_pass wrt (x, times, weights)."""
        X = _as_finite_real_array(x, "x")
        G = _as_finite_real_array(grad_out, "grad_out")
        if X.ndim != G.ndim:
            raise ValidationError("x and grad_out must have the same number of dimensions.")
        unbatched = X.ndim == 2
        if unbatched:
            X = X[None, :, :]
            G = G[None, :, :]
        if X.ndim != 3 or X.shape[1] != self.num_nodes:
            raise ValidationError(
                f"x must have shape (N, F_in) or (B, N, F_in) with N={self.num_nodes}"
                f", got {X.shape}."
            )
        t_vec = _as_finite_real_array(times, "times").reshape(-1)
        W = _as_finite_real_array(weights, "weights")
        B, N, F_in = X.shape
        if W.ndim != 3 or W.shape[0] != t_vec.shape[0] or W.shape[1] != F_in:
            raise ValidationError(
                f"weights must have shape ({t_vec.shape[0]}, {F_in}, F_out), got {W.shape}."
            )
        F_out = W.shape[2]
        if G.shape != (B, N, F_out):
            raise ValidationError(f"grad_out must have shape {(B, N, F_out)}, got {G.shape}.")
        P, dP = self.transition_kernel(t_vec, return_jacobian=True)

        grad_x = np.zeros_like(X)
        grad_t = np.zeros_like(t_vec)
        grad_w = np.zeros_like(W)
        G_2d = G.reshape(B * N, F_out)
        for s in range(t_vec.shape[0]):
            PX = np.matmul(P[s], X)
            grad_w[s] = PX.reshape(B * N, F_in).T @ G_2d
            GW = (G_2d @ W[s].T).reshape(B, N, F_in)
            grad_x += np.matmul(P[s], GW)  # P_s is symmetric
            dPX = np.matmul(dP[s], X)
            grad_t[s] = float(np.vdot(dPX, GW))
        return {
            "x": grad_x[0] if unbatched else grad_x,
            "times": grad_t,
            "weights": grad_w,
        }


def build_torch_quantum_graph_conv(
    operator: QuantumGraphOperator,
    in_features: int,
    out_features: int,
    *,
    init_times: tuple[float, ...] = (0.25, 1.0, 2.5),
    learnable_times: bool = True,
):
    """Build a PyTorch nn.Module implementing multi-scale CTQW graph convolution with smooth
    autograd.
    """
    if not isinstance(operator, QuantumGraphOperator):
        raise ValidationError("operator must be a QuantumGraphOperator.")
    in_features = integer(in_features, "in_features", 1)
    out_features = integer(out_features, "out_features", 1)
    t_arr = _as_finite_real_array(init_times, "init_times").reshape(-1)
    if t_arr.size == 0:
        raise ValidationError("init_times must be non-empty.")
    t_values = tuple(float(v) for v in t_arr)

    import torch
    import torch.nn as nn

    spec = operator.spectrum
    num_nodes = operator.num_nodes

    class TorchQuantumGraphConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_nodes = num_nodes
            self.in_features = in_features
            self.out_features = out_features
            self.register_buffer("evecs", torch.as_tensor(spec.eigenvectors, dtype=torch.float64))
            self.register_buffer("evals", torch.as_tensor(spec.eigenvalues, dtype=torch.float64))
            t_tensor = torch.tensor(t_values, dtype=torch.float64)
            if learnable_times:
                self.times = nn.Parameter(t_tensor)
            else:
                self.register_buffer("times", t_tensor)
            scale = 1.0 / math.sqrt(max(in_features, 1))
            self.weights = nn.Parameter(
                torch.randn(len(t_values), in_features, out_features, dtype=torch.float64) * scale
            )
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                raise ValidationError(
                    f"x must be a floating-point torch.Tensor of shape "
                    f"({self.num_nodes}, {self.in_features}) or "
                    f"(B, {self.num_nodes}, {self.in_features})."
                )
            if x.ndim not in (2, 3):
                raise ValidationError(f"x must have 2 or 3 dimensions, got shape {tuple(x.shape)}.")
            unbatched = x.ndim == 2
            x_in = x.unsqueeze(0) if unbatched else x
            if (
                x_in.shape[0] < 1
                or x_in.shape[1] != self.num_nodes
                or x_in.shape[2] != self.in_features
            ):
                raise ValidationError(
                    f"x must have shape ({self.num_nodes}, {self.in_features}) or "
                    f"(B, {self.num_nodes}, {self.in_features}) with B >= 1, got {tuple(x.shape)}."
                )
            is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()
            if not torch.jit.is_tracing() and not is_compiling:
                if not torch.isfinite(x_in).all():
                    raise ValidationError("x must contain only finite values.")
            V = self.evecs.to(dtype=x_in.dtype, device=x_in.device)
            lam = self.evals.to(dtype=x_in.dtype, device=x_in.device)
            ts = self.times.to(dtype=x_in.dtype, device=x_in.device)
            ws = self.weights.to(dtype=x_in.dtype, device=x_in.device)

            # Batched across all time scales: (S, N, N)
            theta = ts.unsqueeze(1) * lam.unsqueeze(0)
            Vt = V.T
            C = torch.matmul(V.unsqueeze(0) * torch.cos(theta).unsqueeze(1), Vt)
            S_mat = -torch.matmul(V.unsqueeze(0) * torch.sin(theta).unsqueeze(1), Vt)
            # Smooth C^2 + S^2 avoids complex-abs NaN gradient at U_ij = 0
            P = C * C + S_mat * S_mat

            b_sz, n_sz, f_in = x_in.shape
            s_sz = ts.shape[0]
            f_out = ws.shape[2]
            if f_out <= f_in:
                # (B*N, F_in) -> (S, B, N, F_out) -> single 3D bmm (S, N, N) @ (S, N, B*F_out)
                xw = torch.matmul(x_in.reshape(b_sz * n_sz, f_in), ws)  # (S, B*N, F_out)
                xw = (
                    xw.reshape(s_sz, b_sz, n_sz, f_out)
                    .permute(0, 2, 1, 3)
                    .reshape(s_sz, n_sz, b_sz * f_out)
                )
                out = torch.bmm(P, xw).sum(dim=0).reshape(n_sz, b_sz, f_out).transpose(0, 1)
            else:
                x_nbf = x_in.transpose(0, 1).reshape(n_sz, b_sz * f_in)
                px = (
                    torch.matmul(P, x_nbf)
                    .reshape(s_sz, n_sz, b_sz, f_in)
                    .permute(0, 2, 1, 3)
                    .reshape(s_sz, b_sz * n_sz, f_in)
                )
                out = torch.bmm(px, ws).sum(dim=0).reshape(b_sz, n_sz, f_out)

            out = out + self.bias.to(dtype=x_in.dtype, device=x_in.device)
            return out[0] if unbatched else out

    return TorchQuantumGraphConv()


class QuantumSpectralDiffusionLayer:
    """Bessel-Chebyshev Continuous-Time Quantum Walk (CTQW) Graph Diffusion Layer.

    Computes exact unitary Schrödinger graph evolution ``U(t) X = exp(-i t L) X`` on the
    normalized graph Laplacian ``L = I - D^{-1/2} A D^{-1/2}`` (spectrum in ``[0, 2]``) via
    the Jacobi-Anger / Chebyshev polynomial expansion:

    ``exp(-i t L) X = exp(-i t) * sum_{k=0}^K (2 - delta_{k,0}) (-i)^k J_k(t) T_k(L - I) X``

    Runs in ``O(K * |E| * D)`` without ``O(N^3)`` eigendecomposition, strictly preserves
    feature energy (unitary norm invariance, eliminating GNN oversmoothing), and extracts
    multi-scale quantum-walk interference representations.
    """

    def __init__(self, adjacency, *, chebyshev_order: int = 24) -> None:
        self.chebyshev_order = integer(chebyshev_order, "chebyshev_order", 0)
        self._l_tilde_csr = None
        self._l_tilde_dense: np.ndarray | None = None
        self._laplacian_dense: np.ndarray | None = None
        self._c_csr_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        if _is_sparse_matrix(adjacency):
            self._l_tilde_csr, self.num_nodes = _build_l_tilde_csr_from_sparse(adjacency)
            return

        a = _as_finite_real_array(adjacency, "adjacency")
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
            raise ValidationError("adjacency must be a square matrix of size >= 2.")
        n = int(a.shape[0])
        self.num_nodes = n

        # Use O(nnz) sparse CSR path for sparse large graphs to avoid O(N^2) allocations
        if n >= 64 and int(np.count_nonzero(a)) * 4 < n * n:
            import scipy.sparse as sp

            self._l_tilde_csr, _ = _build_l_tilde_csr_from_sparse(sp.csr_matrix(a))
            return

        a = 0.5 * (a + a.T)
        if float(np.min(a)) < -1e-12:
            raise ValidationError("adjacency must be non-negative.")
        np.maximum(a, 0.0, out=a)
        deg = np.sum(a, axis=1)
        isolated = deg <= 1e-12
        inv_sqrt_deg = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)))
        # L_tilde = L - I = -D^{-1/2} A D^{-1/2} - diag(isolated), eigenvalues in [-1, 1]
        l_tilde = -(inv_sqrt_deg[:, None] * a)
        l_tilde *= inv_sqrt_deg[None, :]
        if np.any(isolated):
            l_tilde.flat[np.flatnonzero(isolated) * (n + 1)] -= 1.0
        self._l_tilde_dense = l_tilde

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges,
        weights=None,
        *,
        chebyshev_order: int = 24,
    ) -> QuantumSpectralDiffusionLayer:
        """Construct a sparse CSR QuantumSpectralDiffusionLayer directly from edge
        arrays in O(V+E).
        """
        import scipy.sparse as sp

        n, u, v, w = _normalize_edges(
            num_nodes,
            edges,
            weights,
            min_nodes=2,
            allow_self_loops=True,
            allow_negative_weights=False,
        )
        if u.size > 0:
            off = u != v
            if np.all(off):
                rows = np.concatenate((u, v))
                cols = np.concatenate((v, u))
                data = np.concatenate((w, w))
            else:
                diag = ~off
                rows = np.concatenate((u[off], v[off], u[diag]))
                cols = np.concatenate((v[off], u[off], v[diag]))
                data = np.concatenate((w[off], w[off], w[diag]))
            adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
        else:
            adj = sp.csr_matrix((n, n), dtype=np.float64)
        return cls(adj, chebyshev_order=chebyshev_order)

    @property
    def l_tilde_csr(self):
        """Sparse CSR representation of the rescaled Laplacian L_tilde = L - I."""
        if self._l_tilde_csr is None:
            import scipy.sparse as sp

            self._l_tilde_csr = sp.csr_matrix(self._l_tilde_dense)
        return self._l_tilde_csr

    @property
    def l_tilde(self) -> np.ndarray:
        """Dense (N, N) rescaled Laplacian L_tilde = L - I with spectrum in [-1, 1]."""
        if self._l_tilde_dense is None:
            self._l_tilde_dense = self._l_tilde_csr.toarray()
        return self._l_tilde_dense

    @property
    def laplacian(self) -> np.ndarray:
        """Dense (N, N) normalized graph Laplacian L_sym = diag(active) - D^{-1/2} A D^{-1/2}."""
        if self._laplacian_dense is None:
            lap = self.l_tilde.copy()
            lap.flat[:: self.num_nodes + 1] += 1.0
            self._laplacian_dense = lap
        return self._laplacian_dense

    def _validate_features(self, features: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        raw = np.asarray(features)
        if raw.dtype == np.bool_ or raw.dtype.kind not in "iufc":
            raise ValidationError("features must be a real or complex numeric array.")
        is_real = raw.dtype.kind in "iuf"
        x = raw.astype(np.float64 if is_real else np.complex128, copy=False)
        if x.ndim not in {1, 2}:
            raise ValidationError(f"features must be 1D or 2D, got shape {x.shape}.")
        if not np.all(np.isfinite(x)):
            raise ValidationError("features must contain only finite values.")
        single = x.ndim == 1
        if single:
            x = x[:, None]
        if x.shape[0] != self.num_nodes or x.shape[1] < 1:
            raise ValidationError(
                f"Expected features with {self.num_nodes} nodes and >= 1 feature, got {x.shape}."
            )
        return np.ascontiguousarray(x), single, is_real

    def _cheb_order_for_time(self, t_f: float) -> int:
        if t_f == 0.0:
            return self.chebyshev_order
        return max(
            self.chebyshev_order,
            int(math.ceil(abs(t_f) + 6.0 * (abs(t_f) ** (1.0 / 3.0)) + 12)),
        )

    def evolve_ctqw(self, features: np.ndarray, t: float) -> np.ndarray:
        """Apply unitary CTQW ``exp(-i t L) @ features`` via O(K * |E| * D) Chebyshev recurrence."""
        from scipy.special import jv

        t_f = _validate_real(t, "t")
        x_work, single, is_real = self._validate_features(features)
        k_max = self._cheb_order_for_time(t_f)

        ks = np.arange(k_max + 1)
        jv_vals = jv(ks, t_f)

        try:
            from ..sim import _cpu_kernels as _ck

            c_fn = getattr(_ck, "csr_chebyshev_expm_batch", None)
        except ImportError:
            c_fn = None

        if c_fn is not None:
            coeffs = np.exp(-1j * t_f) * np.where(ks == 0, 1.0, 2.0) * ((-1j) ** ks) * jv_vals
            coeffs = np.ascontiguousarray(coeffs, dtype=np.complex128)
            if self._c_csr_cache is None:
                csr = self.l_tilde_csr
                self._c_csr_cache = (
                    np.ascontiguousarray(csr.indptr, dtype=np.int32),
                    np.ascontiguousarray(csr.indices, dtype=np.int32),
                    np.ascontiguousarray(csr.data, dtype=np.float64),
                )
            ip, ix, dt = self._c_csr_cache
            x_c = np.ascontiguousarray(x_work, dtype=np.complex128)
            out = np.empty_like(x_c)
            c_fn(ip, ix, dt, x_c, coeffs, out)
            return out[:, 0] if single else out

        # Separate real even-k and imaginary odd-k weights of sum_k (2 - delta_{k,0}) (-i)^k J_k(t)
        # T_k
        even_ks = ks[0::2]
        even_signs = np.where((even_ks >> 1) & 1, -1.0, 1.0)
        w_even = np.where(even_ks == 0, 1.0, 2.0) * even_signs * jv_vals[0::2]

        odd_ks = ks[1::2]
        odd_signs = np.where(((odd_ks - 1) >> 1) & 1, 2.0, -2.0)
        w_odd = odd_signs * jv_vals[1::2]

        op = self._l_tilde_csr if self._l_tilde_csr is not None else self._l_tilde_dense

        t_prev = x_work
        acc_even = w_even[0] * t_prev
        acc_odd = np.zeros_like(t_prev)
        if k_max >= 1:
            t_cur = op @ t_prev
            w1 = float(w_odd[0])
            if w1 != 0.0:
                acc_odd += w1 * t_cur
            for k in range(2, k_max + 1):
                t_next = op @ t_cur
                t_next *= 2.0
                t_next -= t_prev
                if (k & 1) == 0:
                    wk = float(w_even[k >> 1])
                    if wk != 0.0:
                        acc_even += wk * t_next
                else:
                    wk = float(w_odd[k >> 1])
                    if wk != 0.0:
                        acc_odd += wk * t_next
                t_prev, t_cur = t_cur, t_next

        ct = math.cos(t_f)
        st = math.sin(t_f)
        if is_real:
            out = np.empty(x_work.shape, dtype=np.complex128)
            out.real = ct * acc_even + st * acc_odd
            out.imag = -st * acc_even + ct * acc_odd
        else:
            out = complex(ct, -st) * (acc_even + 1.0j * acc_odd)
        return out[:, 0] if single else out

    def multiscale_interference_features(
        self,
        features: np.ndarray,
        times: tuple[float, ...] = (0.5, 1.5, 3.0),
    ) -> np.ndarray:
        """Extract real+imag multi-scale CTQW interference features across evolution times."""
        from scipy.special import jv

        t_arr = _as_finite_real_array(times, "times").reshape(-1)
        if t_arr.size == 0:
            raise ValidationError("times must be non-empty.")

        x_work, _single, is_real = self._validate_features(features)
        s_count = int(t_arr.shape[0])
        n, d = x_work.shape
        k_max = max(self._cheb_order_for_time(float(t)) for t in t_arr)

        ks = np.arange(k_max + 1)
        jv_mat = jv(ks[None, :], t_arr[:, None])  # (S, k_max + 1)

        even_ks = ks[0::2]
        even_scale = np.where(even_ks == 0, 1.0, 2.0) * np.where((even_ks >> 1) & 1, -1.0, 1.0)
        w_even = jv_mat[:, 0::2] * even_scale[None, :]  # (S, n_even)

        odd_ks = ks[1::2]
        odd_scale = np.where(((odd_ks - 1) >> 1) & 1, 2.0, -2.0)
        w_odd = jv_mat[:, 1::2] * odd_scale[None, :]  # (S, n_odd)

        op = self._l_tilde_csr if self._l_tilde_csr is not None else self._l_tilde_dense

        # Shared single Chebyshev recurrence across all S time scales
        t_prev = x_work
        acc_even = w_even[:, 0, None, None] * t_prev[None, :, :]
        acc_odd = np.zeros((s_count, n, d), dtype=x_work.dtype)

        if k_max >= 1:
            t_cur = op @ t_prev
            w1 = w_odd[:, 0]
            if np.any(w1 != 0.0):
                acc_odd += w1[:, None, None] * t_cur[None, :, :]
            for k in range(2, k_max + 1):
                t_next = op @ t_cur
                t_next *= 2.0
                t_next -= t_prev
                if (k & 1) == 0:
                    wk = w_even[:, k >> 1]
                    if np.any(wk != 0.0):
                        acc_even += wk[:, None, None] * t_next[None, :, :]
                else:
                    wk = w_odd[:, k >> 1]
                    if np.any(wk != 0.0):
                        acc_odd += wk[:, None, None] * t_next[None, :, :]
                t_prev, t_cur = t_cur, t_next

        out = np.empty((n, 2 * s_count * d), dtype=np.float64)
        cos_t = np.cos(t_arr)
        sin_t = np.sin(t_arr)
        if is_real:
            for s in range(s_count):
                ct = float(cos_t[s])
                st = float(sin_t[s])
                ae = acc_even[s]
                ao = acc_odd[s]
                base = 2 * s * d
                out[:, base : base + d] = ct * ae + st * ao
                out[:, base + d : base + 2 * d] = -st * ae + ct * ao
        else:
            for s in range(s_count):
                psi = complex(float(cos_t[s]), -float(sin_t[s])) * (acc_even[s] + 1.0j * acc_odd[s])
                base = 2 * s * d
                out[:, base : base + d] = psi.real
                out[:, base + d : base + 2 * d] = psi.imag
        return out


def edge_color_layers(num_nodes: int, edges) -> list[np.ndarray]:
    """Partition undirected graph edges into conflict-free parallel matching layers.

    Uses O(E) greedy bitmask edge coloring so that no two edges in the same layer share
    a vertex, minimizing two-qubit gate depth (<= max_degree + 1) for graph-state and
    QAOA circuits on large sparse graphs.
    """
    n, u, v, _ = _normalize_edges(num_nodes, edges, allow_self_loops=False)
    m = u.shape[0]
    if m == 0:
        return []

    used = [0] * n
    layers_idx: list[list[int]] = []
    u_list = u.tolist()
    v_list = v.tolist()

    for idx in range(m):
        a = u_list[idx]
        b = v_list[idx]
        both = used[a] | used[b]
        free_bit = (~both) & (both + 1)
        color = free_bit.bit_length() - 1
        used[a] |= free_bit
        used[b] |= free_bit
        if color == len(layers_idx):
            layers_idx.append([idx])
        else:
            layers_idx[color].append(idx)

    return [np.asarray(layer, dtype=np.int64) for layer in layers_idx]


def build_graph_state_circuit(num_nodes: int, edges, *, color_edges: bool = True):
    """Build an n-qubit graph-state / cluster-state circuit in O(V + E) single-shot IR assembly.

    Applies H on every qubit followed by CZ on every edge, ordered into edge-colored
    parallel matching layers when ``color_edges=True`` for minimum circuit depth.
    """
    from ..ir.core import Circuit, Operation

    n, u, v, _ = _normalize_edges(num_nodes, edges, allow_self_loops=False)
    ops: list[Operation] = [Operation("h", (q,)) for q in range(n)]
    if u.size > 0:
        if color_edges:
            layers = edge_color_layers(n, (u, v))
            for layer in layers:
                lu = u[layer].tolist()
                lv = v[layer].tolist()
                ops.extend(Operation("cz", (a, b)) for a, b in zip(lu, lv, strict=False))
        else:
            ops.extend(
                Operation("cz", (a, b)) for a, b in zip(u.tolist(), v.tolist(), strict=False)
            )
    return Circuit(n, ops)


def build_qaoa_graph_circuit(
    num_nodes: int,
    edges,
    gammas,
    betas,
    *,
    weights=None,
    color_edges: bool = True,
):
    """Build a p-layer QAOA circuit (H + layered RZZ + RX) in O(p * (V + E)) single-shot IR."""
    from ..ir.core import Circuit, Operation

    n, u, v, w = _normalize_edges(
        num_nodes, edges, weights, allow_self_loops=False, allow_negative_weights=True
    )
    g_arr = _as_finite_real_array(gammas, "gammas").reshape(-1)
    b_arr = _as_finite_real_array(betas, "betas").reshape(-1)
    if g_arr.size == 0 or g_arr.shape != b_arr.shape:
        raise ValidationError("gammas and betas must be non-empty 1D arrays of equal length.")

    if u.size > 0:
        if color_edges:
            order = np.concatenate(edge_color_layers(n, (u, v)))
            u_ord = u[order].tolist()
            v_ord = v[order].tolist()
            w_ord = w[order].tolist()
        else:
            u_ord = u.tolist()
            v_ord = v.tolist()
            w_ord = w.tolist()
    else:
        u_ord = v_ord = w_ord = []

    ops: list[Operation] = [Operation("h", (q,)) for q in range(n)]
    for gamma, beta in zip(g_arr.tolist(), b_arr.tolist(), strict=False):
        two_g = 2.0 * gamma
        ops.extend(
            Operation("rzz", (a, b), (two_g * wt,))
            for a, b, wt in zip(u_ord, v_ord, w_ord, strict=False)
        )
        two_b = 2.0 * beta
        ops.extend(Operation("rx", (q,), (two_b,)) for q in range(n))
    return Circuit(n, ops)


def build_maxcut_hamiltonian(num_nodes: int, edges, weights=None):
    """Assemble the MaxCut sparse Pauli Hamiltonian H = sum_e (w_e / 2)(I - Z_u Z_v) in O(E)."""
    from ..ir.observables import SparseHamiltonian, SparsePauliString

    n, u, v, w = _normalize_edges(
        num_nodes, edges, weights, allow_self_loops=False, allow_negative_weights=True
    )
    if u.size == 0:
        return SparseHamiltonian((SparsePauliString(n, (), 0.0),))

    total_const = 0.5 * float(np.sum(w))
    terms: list[SparsePauliString] = [SparsePauliString(n, (), total_const)]
    for a, b, wt in zip(u.tolist(), v.tolist(), w.tolist(), strict=False):
        if wt != 0.0:
            sites = ((a, "Z"), (b, "Z")) if a < b else ((b, "Z"), (a, "Z"))
            terms.append(SparsePauliString(n, sites, -0.5 * wt))
    return SparseHamiltonian(tuple(terms))


def build_ising_hamiltonian(num_nodes: int, edges, weights=None, fields=None):
    """Assemble the Ising sparse Pauli Hamiltonian H = sum_e J_e Z_u Z_v + sum_i h_i
    Z_i in O(V+E).
    """
    from ..ir.observables import SparseHamiltonian, SparsePauliString

    n, u, v, w = _normalize_edges(
        num_nodes, edges, weights, allow_self_loops=False, allow_negative_weights=True
    )
    terms: list[SparsePauliString] = []
    for a, b, wt in zip(u.tolist(), v.tolist(), w.tolist(), strict=False):
        if wt != 0.0:
            sites = ((a, "Z"), (b, "Z")) if a < b else ((b, "Z"), (a, "Z"))
            terms.append(SparsePauliString(n, sites, wt))

    if fields is not None:
        h = _as_finite_real_array(fields, "fields").reshape(-1)
        if h.shape[0] != n:
            raise ValidationError(f"fields must have length {n}, got {h.shape[0]}.")
        nz = np.flatnonzero(h != 0.0)
        for q, val in zip(nz.tolist(), h[nz].tolist(), strict=False):
            terms.append(SparsePauliString(n, ((q, "Z"),), val))

    if not terms:
        terms.append(SparsePauliString(n, (), 0.0))
    return SparseHamiltonian(tuple(terms))


__all__ = [
    "LaplacianSpectrum",
    "QuantumGraphOperator",
    "QuantumSpectralDiffusionLayer",
    "build_graph_state_circuit",
    "build_ising_hamiltonian",
    "build_maxcut_hamiltonian",
    "build_qaoa_graph_circuit",
    "build_torch_quantum_graph_conv",
    "edge_color_layers",
]
