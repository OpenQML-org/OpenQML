"""Continuous-Time Quantum Walk (CTQW) Graph Neural Operators & Spectral Message Passing."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import integer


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
        A = _as_finite_real_array(adjacency, "adjacency")
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
            raise ValidationError("adjacency must be a non-empty square (N, N) matrix.")
        A = 0.5 * (A + A.T)
        if float(np.min(A)) < -self._eps:
            raise ValidationError("adjacency must be non-negative.")
        A = np.maximum(A, 0.0)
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
        deg = np.sum(A, axis=1)
        isolated = deg <= self._eps
        inv_sqrt_d = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, self._eps)))
        active = (~isolated).astype(np.float64)
        L_sym = np.diag(active) - (inv_sqrt_d[:, None] * A) * inv_sqrt_d[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        evals, evecs = np.linalg.eigh(L_sym)
        evals = np.clip(evals, 0.0, 2.0)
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
        # Phase reduction mod 2*pi for large |t| stability
        theta = np.remainder(float(t) * lam, 2.0 * math.pi)
        C = (V * np.cos(theta)[None, :]) @ V.T
        S = -(V * np.sin(theta)[None, :]) @ V.T
        return C, S

    def propagator(self, times: float | np.ndarray) -> np.ndarray:
        """Compute CTQW unitary U(t) = exp(-i t L_sym) for scalar or 1D times."""
        t_arr = _as_finite_real_array(times, "times")
        scalar = t_arr.ndim == 0
        t_list = [float(t_arr)] if scalar else [float(v) for v in t_arr.reshape(-1)]
        if not t_list:
            return np.empty((0, self.num_nodes, self.num_nodes), dtype=np.complex128)
        out = []
        for t in t_list:
            C, S = self._cs_matrices(t)
            out.append(C + 1.0j * S)
        return out[0] if scalar else np.stack(out, axis=0)

    def transition_kernel(
        self,
        times: float | np.ndarray,
        *,
        return_jacobian: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute doubly-stochastic CTQW transition kernel P(t) = |U(t)|^2 and optional dP/dt."""
        t_arr = _as_finite_real_array(times, "times")
        scalar = t_arr.ndim == 0
        t_list = [float(t_arr)] if scalar else [float(v) for v in t_arr.reshape(-1)]
        spec = self.spectrum
        V = spec.eigenvectors
        lam = spec.eigenvalues
        ps = []
        dps = []
        for t in t_list:
            theta = np.remainder(t * lam, 2.0 * math.pi)
            c_th = np.cos(theta)
            s_th = np.sin(theta)
            C = (V * c_th[None, :]) @ V.T
            S = -(V * s_th[None, :]) @ V.T
            P = np.maximum(C * C + S * S, 0.0)
            ps.append(P)
            if return_jacobian:
                dC = -(V * (lam * s_th)[None, :]) @ V.T
                dS = -(V * (lam * c_th)[None, :]) @ V.T
                dps.append(2.0 * (C * dC + S * dS))
        if not t_list:
            empty = np.empty((0, self.num_nodes, self.num_nodes), dtype=np.float64)
            return (empty, empty.copy()) if return_jacobian else empty
        P_out = ps[0] if scalar else np.stack(ps, axis=0)
        if not return_jacobian:
            return P_out
        dP_out = dps[0] if scalar else np.stack(dps, axis=0)
        return P_out, dP_out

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
        if W.ndim != 3 or W.shape[0] != t_vec.shape[0] or W.shape[1] != X.shape[2]:
            raise ValidationError(
                f"weights must have shape ({t_vec.shape[0]}, {X.shape[2]}, F_out), got {W.shape}."
            )
        P = self.transition_kernel(t_vec)  # (S, N, N)
        # sum_s P_s @ X @ W_s
        out = np.zeros((X.shape[0], self.num_nodes, W.shape[2]), dtype=np.float64)
        for s in range(t_vec.shape[0]):
            out += np.einsum("ij,bjf,fo->bio", P[s], X, W[s])
        if residual_weight is not None:
            res_w = _as_finite_real_array(residual_weight, "residual_weight")
            if res_w.shape != (X.shape[2], W.shape[2]):
                raise ValidationError(
                    f"residual_weight must have shape {(X.shape[2], W.shape[2])}, got "
                    f"{res_w.shape}."
                )
            out += np.einsum("bjf,fo->bjo", X, res_w)
        if bias is not None:
            b_arr = _as_finite_real_array(bias, "bias").reshape(-1)
            if b_arr.shape != (W.shape[2],):
                raise ValidationError(f"bias must have length {W.shape[2]}, got {b_arr.shape[0]}.")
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
        if W.ndim != 3 or W.shape[0] != t_vec.shape[0] or W.shape[1] != X.shape[2]:
            raise ValidationError(
                f"weights must have shape ({t_vec.shape[0]}, {X.shape[2]}, F_out), got {W.shape}."
            )
        if G.shape != (X.shape[0], self.num_nodes, W.shape[2]):
            raise ValidationError(
                f"grad_out must have shape {(X.shape[0], self.num_nodes, W.shape[2])}"
                f", got {G.shape}."
            )
        P, dP = self.transition_kernel(t_vec, return_jacobian=True)

        grad_x = np.zeros_like(X)
        grad_t = np.zeros_like(t_vec)
        grad_w = np.zeros_like(W)
        for s in range(t_vec.shape[0]):
            PX = np.einsum("ij,bjf->bif", P[s], X)
            grad_w[s] = np.einsum("bif,bio->fo", PX, G)
            GW = np.einsum("bio,fo->bif", G, W[s])
            grad_x += np.einsum("ij,bif->bjf", P[s], GW)  # P_s is symmetric
            dPX = np.einsum("ij,bjf->bif", dP[s], X)
            grad_t[s] = float(np.sum(dPX * GW))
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
            out = torch.zeros(
                x_in.shape[0], V.shape[0], ws.shape[2], dtype=x_in.dtype, device=x_in.device
            )
            for s in range(ts.shape[0]):
                theta = ts[s] * lam
                C = (V * torch.cos(theta).unsqueeze(0)) @ V.T
                S = -(V * torch.sin(theta).unsqueeze(0)) @ V.T
                # Smooth C^2 + S^2 avoids complex-abs NaN gradient at U_ij = 0
                P = C * C + S * S
                out = out + torch.einsum("ij,bjf,fo->bio", P, x_in, ws[s])
            out = out + self.bias.to(dtype=x_in.dtype, device=x_in.device)
            return out[0] if unbatched else out

    return TorchQuantumGraphConv()


__all__ = [
    "LaplacianSpectrum",
    "QuantumGraphOperator",
    "QuantumSpectralDiffusionLayer",
    "build_torch_quantum_graph_conv",
]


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

    def __init__(self, adjacency: np.ndarray, *, chebyshev_order: int = 24) -> None:
        a = _as_finite_real_array(adjacency, "adjacency")
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
            raise ValidationError("adjacency must be a square matrix of size >= 2.")
        a = 0.5 * (a + a.T)
        if float(np.min(a)) < -1e-12:
            raise ValidationError("adjacency must be non-negative.")
        a = np.maximum(a, 0.0)
        self.chebyshev_order = integer(chebyshev_order, "chebyshev_order", 0)
        deg = np.sum(a, axis=1)
        isolated = deg <= 1e-12
        inv_sqrt_deg = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)))
        norm_adj = (inv_sqrt_deg[:, None] * a) * inv_sqrt_deg[None, :]
        self.num_nodes = int(a.shape[0])
        active = (~isolated).astype(np.float64)
        # Normalized Laplacian L = diag(active) - norm_adj has eigenvalues in [0, 2]
        # (isolated nodes have eigenvalue 0 and zero phase drift);
        # Rescaled L_tilde = L - I has eigenvalues strictly in [-1, 1].
        self.laplacian = np.diag(active) - norm_adj
        self.l_tilde = self.laplacian - np.eye(self.num_nodes, dtype=np.float64)

    def evolve_ctqw(self, features: np.ndarray, t: float) -> np.ndarray:
        """Apply unitary CTQW ``exp(-i t L) @ features`` via O(K * |E| * D) Chebyshev recurrence."""
        from scipy.special import jv

        t_f = _validate_real(t, "t")
        raw = np.asarray(features)
        if raw.dtype == np.bool_ or raw.dtype.kind not in "iufc":
            raise ValidationError("features must be a real or complex numeric array.")
        x = raw.astype(np.complex128, copy=False)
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
        k_max = (
            self.chebyshev_order
            if t_f == 0.0
            else max(
                self.chebyshev_order,
                int(math.ceil(abs(t_f) + 6.0 * (abs(t_f) ** (1.0 / 3.0)) + 12)),
            )
        )
        ks = np.arange(k_max + 1)
        coeffs = np.exp(-1j * t_f) * np.where(ks == 0, 1.0, 2.0) * ((-1j) ** ks) * jv(ks, t_f)
        coeffs = np.ascontiguousarray(coeffs, dtype=np.complex128)

        try:
            from ..sim import _cpu_kernels as _ck

            c_fn = getattr(_ck, "csr_chebyshev_expm_batch", None)
        except ImportError:
            c_fn = None

        if c_fn is not None:
            import scipy.sparse as _sp

            csr = _sp.csr_matrix(self.l_tilde)
            ip = np.ascontiguousarray(csr.indptr, dtype=np.int32)
            ix = np.ascontiguousarray(csr.indices, dtype=np.int32)
            dt = np.ascontiguousarray(csr.data, dtype=np.float64)
            x_c = np.ascontiguousarray(x, dtype=np.complex128)
            out = np.empty_like(x_c)
            c_fn(ip, ix, dt, x_c, coeffs, out)
            return out[:, 0] if single else out

        t_prev = x
        acc = coeffs[0] * t_prev
        if k_max >= 1:
            t_cur = self.l_tilde @ x
            acc = acc + coeffs[1] * t_cur
            for k in range(2, k_max + 1):
                t_next = 2.0 * (self.l_tilde @ t_cur) - t_prev
                acc = acc + coeffs[k] * t_next
                t_prev, t_cur = t_cur, t_next
        return acc[:, 0] if single else acc

    def multiscale_interference_features(
        self,
        features: np.ndarray,
        times: tuple[float, ...] = (0.5, 1.5, 3.0),
    ) -> np.ndarray:
        """Extract real+imag multi-scale CTQW interference features across evolution times."""
        t_arr = _as_finite_real_array(times, "times").reshape(-1)
        if t_arr.size == 0:
            raise ValidationError("times must be non-empty.")
        blocks = []
        for t in t_arr:
            psi = self.evolve_ctqw(features, float(t))
            if psi.ndim == 1:
                psi = psi[:, None]
            blocks.append(psi.real)
            blocks.append(psi.imag)
        return np.concatenate(blocks, axis=-1)
