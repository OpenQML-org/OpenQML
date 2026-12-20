"""Quantum Circuit Born Machine (QCBM) Multivariate Copula & Tail-Dependence Stress Testing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError


@dataclass(frozen=True)
class QuantumCopulaConfig:
    """Configuration for QCBM Multivariate Copula modeling."""

    n_assets: int
    qubits_per_asset: int = 3
    n_layers: int = 2
    bandwidth_multipliers: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    dequantize: bool = True
    tail_quantile: float = 0.10
    lr: float = 0.15
    max_iters: int = 40
    seed: int = 42


@dataclass(frozen=True)
class CopulaFitResult:
    """Fitted QCBM Copula parameters, MMD^2 convergence, and empirical tail dependence."""

    theta: np.ndarray
    mmd2_history: np.ndarray
    lambda_lower: np.ndarray
    lambda_upper: np.ndarray
    bandwidths: np.ndarray


def _check_int(val: object, name: str, *, min_value: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer >= {min_value}.")
    ival = int(val)
    if ival < min_value:
        raise ValidationError(f"{name} must be an integer >= {min_value}.")
    return ival


def _check_real_scalar(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a finite real number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValidationError(f"{name} must be finite.")
    return fval


def _check_real_array(arr: object, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu":
        raise ValidationError(f"{name} must contain real numeric values.")
    return np.asarray(raw, dtype=np.float64)


def _empirical_pit(returns: np.ndarray) -> np.ndarray:
    """Weibull empirical probability integral transform with exact mid-ranks for ties."""
    Y = np.asarray(returns, dtype=np.float64)
    n, d = Y.shape
    U = np.empty_like(Y)
    for j in range(d):
        col = Y[:, j]
        order = np.argsort(col, kind="mergesort")
        sorted_col = col[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            end = i + 1
            while end < n and sorted_col[end] == sorted_col[i]:
                end += 1
            # 1-based mid-rank for tie group [i, end): 0.5 * ((i + 1) + end)
            avg_rank = 0.5 * (float(i + 1) + float(end))
            ranks[order[i:end]] = avg_rank
            i = end
        U[:, j] = ranks / (n + 1.0)
    return np.clip(U, 1e-6, 1.0 - 1e-6)


def _rbf_multi_kernel(A: np.ndarray, B: np.ndarray, bandwidths: np.ndarray) -> np.ndarray:
    bw = np.asarray(bandwidths, dtype=np.float64).reshape(-1)
    if bw.size == 0 or not np.all(np.isfinite(bw)) or np.any(bw <= 0.0):
        raise ValidationError("bandwidths must be non-empty with finite strictly positive values.")
    sq_a = np.sum(A * A, axis=1, keepdims=True)
    sq_b = np.sum(B * B, axis=1, keepdims=True).T
    dist_sq = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
    out = np.zeros_like(dist_sq)
    for s in bw:
        out += np.exp(-0.5 * dist_sq / (s * s))
    return out / float(bw.size)


class QuantumCopulaPlan:
    """QCBM Copula modeling nonlinear multivariate tail dependence & stress scenarios.

    Encodes d assets across n = d * qubits_per_asset qubits, maps Born probabilities
    p_theta(x) = |<x|U(theta)|0>|^2 onto uniform marginals u in (0, 1)^d, trains via
    multi-bandwidth RBF MMD^2 with exact parameter-shift gradients, and generates
    joint tail-stress scenarios.
    """

    def __init__(self, config: QuantumCopulaConfig) -> None:
        n_assets = _check_int(config.n_assets, "n_assets", min_value=2)
        qubits_per_asset = _check_int(config.qubits_per_asset, "qubits_per_asset", min_value=1)
        _check_int(config.n_layers, "n_layers", min_value=1)
        _check_int(config.max_iters, "max_iters", min_value=1)
        _check_int(config.seed, "seed", min_value=0)
        from ..compute.kernel import check_qubit_memory_budget

        n_total = n_assets * qubits_per_asset
        check_qubit_memory_budget(
            n_total,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="QCBM Copula statevector",
        )
        try:
            bw_mults = tuple(config.bandwidth_multipliers)
        except TypeError as exc:
            raise ValidationError(
                "bandwidth_multipliers must be non-empty with finite positive values."
            ) from exc
        if not bw_mults or any(
            _check_real_scalar(m, "bandwidth_multipliers") <= 0.0 for m in bw_mults
        ):
            raise ValidationError(
                "bandwidth_multipliers must be non-empty with finite positive values."
            )
        tq = _check_real_scalar(config.tail_quantile, "tail_quantile")
        if not (0.0 < tq <= 0.25):
            raise ValidationError("tail_quantile must lie in (0, 0.25].")
        lr_val = _check_real_scalar(config.lr, "lr")
        if lr_val <= 0.0:
            raise ValidationError("lr must be finite and strictly positive.")
        self.config = config
        self.n_qubits = n_total
        self._n_params = config.n_layers * n_total
        self._theta: np.ndarray | None = None
        self._sorted_marginals: np.ndarray | None = None
        # Precompute lattice grid points u_grid of shape (2^n, d) at bin midpoints
        n_states = 1 << n_total
        m = config.qubits_per_asset
        d = config.n_assets
        grid = np.empty((n_states, d), dtype=np.float64)
        states = np.arange(n_states, dtype=np.int64)
        scale = float(1 << m)
        for j in range(d):
            shift = (d - 1 - j) * m
            kj = (states >> shift) & ((1 << m) - 1)
            grid[:, j] = (kj + 0.5) / scale
        self._u_grid = np.clip(grid, 1e-6, 1.0 - 1e-6)

    def _cx_ring_perm(self) -> np.ndarray:
        perm = getattr(self, "_cached_cx_perm", None)
        if perm is not None:
            return perm
        n = self.n_qubits
        dim = 1 << n
        idx = np.arange(dim, dtype=np.int64)
        for q in range(n - 1):
            c_shift = n - 1 - q
            t_mask = 1 << (n - 2 - q)
            idx ^= ((idx >> c_shift) & 1) * t_mask
        if n > 2:
            t_mask = 1 << (n - 1)
            idx ^= (idx & 1) * t_mask
        self._cached_cx_perm = idx
        self._cached_cx_inv_perm = np.argsort(idx)
        return idx

    def _apply_ry_real(self, psi: np.ndarray, q: int, angle: float) -> np.ndarray:
        n = self.n_qubits
        c = math.cos(0.5 * angle)
        s = math.sin(0.5 * angle)
        view = psi.reshape(1 << q, 2, 1 << (n - 1 - q))
        v0 = view[:, 0, :].copy()
        v1 = view[:, 1, :].copy()
        view[:, 0, :] = c * v0 - s * v1
        view[:, 1, :] = s * v0 + c * v1
        return psi

    def _forward_and_adjoint_grad(
        self, theta: np.ndarray, grad_p: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = self.n_qubits
        n_layers = self.config.n_layers
        perm = self._cx_ring_perm()
        inv_perm = self._cached_cx_inv_perm
        psi = np.zeros(1 << n, dtype=np.float64)
        psi[0] = 1.0
        idx = 0
        for _ in range(n_layers):
            for q in range(n):
                self._apply_ry_real(psi, q, float(theta[idx]))
                idx += 1
            psi = psi[inv_perm]
        probs = psi * psi
        probs_sum = float(np.sum(probs))
        probs_norm = probs / probs_sum
        if grad_p is None:
            return probs_norm, None

        # Exact adjoint backward pass for L(p) with dL/dp = grad_p (p = psi^2)
        lam = 2.0 * (grad_p / probs_sum) * psi
        grad = np.empty_like(theta)
        idx = self._n_params - 1
        for _ in range(n_layers - 1, -1, -1):
            psi = psi[perm]
            lam = lam[perm]
            for q in range(n - 1, -1, -1):
                angle = float(theta[idx])
                self._apply_ry_real(psi, q, -angle)
                # dRY/dtheta |psi_before> = 0.5 * (-Y_i) @ RY(angle)|psi_before>
                # d|psi_after>/dtheta = 0.5 * [[0, -1], [1, 0]] |psi_after>
                view_p = psi.reshape(1 << q, 2, 1 << (n - 1 - q))
                view_l = lam.reshape(1 << q, 2, 1 << (n - 1 - q))
                c = math.cos(0.5 * angle)
                s = math.sin(0.5 * angle)
                p0 = view_p[:, 0, :]
                p1 = view_p[:, 1, :]
                dp0 = -0.5 * (s * p0 + c * p1)
                dp1 = 0.5 * (c * p0 - s * p1)
                grad[idx] = float(np.sum(view_l[:, 0, :] * dp0 + view_l[:, 1, :] * dp1))
                self._apply_ry_real(lam, q, -angle)
                idx -= 1
        return probs_norm, grad

    def _probabilities(self, theta: np.ndarray) -> np.ndarray:
        probs, _ = self._forward_and_adjoint_grad(theta, None)
        return probs

    def fit(self, returns: np.ndarray) -> CopulaFitResult:
        """Fit QCBM copula to historical asset returns (N, d) via exact parameter-shift MMD^2."""
        Y = _check_real_array(returns, "returns")
        if Y.ndim != 2 or Y.shape[1] != self.config.n_assets or Y.shape[0] < 10:
            raise ValidationError(f"returns must have shape (N >= 10, {self.config.n_assets}).")
        if not np.all(np.isfinite(Y)):
            raise ValidationError("returns must contain only finite values.")
        self._sorted_marginals = np.sort(Y, axis=0)
        V = _empirical_pit(Y)

        # Median-heuristic multi-scale bandwidths
        sub = V[: min(200, V.shape[0])]
        sq = np.sum(sub * sub, axis=1, keepdims=True)
        dmat = np.sqrt(np.maximum(sq + sq.T - 2.0 * (sub @ sub.T), 0.0))
        med = max(float(np.median(dmat[np.triu_indices_from(dmat, k=1)])), 1e-3)
        bandwidths = np.array(
            [c * med for c in self.config.bandwidth_multipliers], dtype=np.float64
        )

        # Precompute kernel matrices K_gg (2^n x 2^n), K_gd (2^n x N), and data term
        K_gg = _rbf_multi_kernel(self._u_grid, self._u_grid, bandwidths)
        K_gd = _rbf_multi_kernel(self._u_grid, V, bandwidths)
        K_dd = _rbf_multi_kernel(V, V, bandwidths)
        k_gd_mean = np.mean(K_gd, axis=1)  # (2^n,)
        data_term = float(np.mean(K_dd))

        rng = np.random.default_rng(self.config.seed)
        theta = rng.uniform(-0.5, 0.5, size=self._n_params)
        m_adam = np.zeros_like(theta)
        v_adam = np.zeros_like(theta)
        history: list[float] = []

        for step in range(1, self.config.max_iters + 1):
            p = self._probabilities(theta)
            mmd2 = float(p @ (K_gg @ p) - 2.0 * np.dot(p, k_gd_mean) + data_term)
            history.append(mmd2)

            # Exact adjoint gradient: d(MMD^2)/dtheta_k = 2 * (dp/dtheta_k)^T (K_gg p - k_gd_mean)
            grad_p = 2.0 * (K_gg @ p - k_gd_mean)
            _, grad = self._forward_and_adjoint_grad(theta, grad_p)

            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            mh = m_adam / (1.0 - 0.9**step)
            vh = v_adam / (1.0 - 0.999**step)
            theta = theta - self.config.lr * mh / (np.sqrt(vh) + 1e-8)

        self._theta = theta.copy()
        u_samp = self.sample_uniform(
            max(1024, 16 * (1 << self.config.qubits_per_asset)), theta=theta
        )
        lam_l, lam_u = self.compute_tail_dependence(u_samp, q=self.config.tail_quantile)
        return CopulaFitResult(
            theta=theta,
            mmd2_history=np.asarray(history, dtype=np.float64),
            lambda_lower=lam_l,
            lambda_upper=lam_u,
            bandwidths=bandwidths,
        )

    def sample_uniform(
        self, n_samples: int, *, theta: np.ndarray | None = None, seed: int | None = None
    ) -> np.ndarray:
        """Draw dequantized uniform copula samples U in (0, 1)^d from the fitted QCBM."""
        n_samples = _check_int(n_samples, "n_samples", min_value=1)
        if seed is not None:
            seed = _check_int(seed, "seed", min_value=0)
        th = self._theta if theta is None else _check_real_array(theta, "theta").reshape(-1)
        if th is None:
            raise ValidationError("Call fit() first or pass theta explicitly.")
        if th.shape != (self._n_params,) or not np.all(np.isfinite(th)):
            raise ValidationError(f"theta must be finite with length {self._n_params}.")
        probs = self._probabilities(th)
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        idx = rng.choice(len(probs), size=n_samples, replace=True, p=probs)
        u = self._u_grid[idx].copy()
        if self.config.dequantize:
            half_bin = 0.5 / (1 << self.config.qubits_per_asset)
            u += rng.uniform(-half_bin, half_bin, size=u.shape)
        return np.clip(u, 1e-6, 1.0 - 1e-6)

    def compute_tail_dependence(
        self, u_samples: np.ndarray, *, q: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute empirical lower & upper pairwise tail dependence matrices (d, d)."""
        U = _check_real_array(u_samples, "u_samples")
        q_val = self.config.tail_quantile if q is None else _check_real_scalar(q, "q")
        if not (0.0 < q_val <= 0.25):
            raise ValidationError("tail quantile q must lie in (0, 0.25].")
        if U.ndim != 2 or U.shape[0] < 1 or U.shape[1] != self.config.n_assets:
            raise ValidationError(f"u_samples must have shape (M >= 1, {self.config.n_assets}).")
        if not np.all(np.isfinite(U)):
            raise ValidationError("u_samples must contain only finite values.")
        if np.any(U < 0.0) or np.any(U > 1.0):
            raise ValidationError("u_samples must lie within [0.0, 1.0].")
        m_samples, d = U.shape
        target = q_val * float(m_samples)
        low = np.zeros((m_samples, d), dtype=np.float64)
        high = np.zeros((m_samples, d), dtype=np.float64)

        def _fractional_tail_weights(col: np.ndarray) -> np.ndarray:
            """Rank-based lower-tail weights summing to q * M with exact tie-splitting."""
            w = np.zeros(m_samples, dtype=np.float64)
            s = np.sort(col)
            k_idx = max(0, min(m_samples - 1, int(math.ceil(target)) - 1))
            thresh = s[k_idx]
            strict = col < thresh
            n_strict = int(np.sum(strict))
            w[strict] = 1.0
            rem = target - float(n_strict)
            if rem > 0.0:
                tied = col == thresh
                n_tied = int(np.sum(tied))
                if n_tied > 0:
                    w[tied] = min(1.0, rem / float(n_tied))
            return w

        for j in range(d):
            col = U[:, j]
            if float(np.ptp(col)) <= 0.0:
                # Constant / zero-variance column has zero off-diagonal tail dependence.
                continue
            low[:, j] = _fractional_tail_weights(col)
            high[:, j] = _fractional_tail_weights(-col)

        def _tail_matrix(weights: np.ndarray) -> np.ndarray:
            # For unit-sum-q_M weights w_j (mean q_val), the exact identity
            # P(A & B) / q = q + (1 - q) * corr(w_i, w_j) matches (w^T w) / (q M)
            # identically on tie-free data, avoids inflation on independent discrete
            # grids, preserves 1.0 on comonotonic discrete grids, and yields 0.0
            # off-diagonal for zero-variance/constant columns.
            centered = weights - np.mean(weights, axis=0, keepdims=True)
            norms = np.sqrt(np.sum(centered * centered, axis=0))
            denom = np.outer(norms, norms)
            lam = np.zeros((d, d), dtype=np.float64)
            valid = denom > 1e-15
            if np.any(valid):
                corr = (centered.T @ centered)[valid] / denom[valid]
                lam[valid] = np.clip(q_val + (1.0 - q_val) * corr, 0.0, 1.0)
            np.fill_diagonal(lam, 1.0)
            return lam

        lam_l = _tail_matrix(low)
        lam_u = _tail_matrix(high)
        return lam_l, lam_u

    def generate_stress_scenarios(
        self,
        n_scenarios: int,
        *,
        alpha: float = 0.10,
        anchor_asset: int | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Sample joint lower-tail stress scenarios mapped back to empirical asset return
        marginals.
        """
        if self._theta is None or self._sorted_marginals is None:
            raise ValidationError("Call fit(returns) before generating stress scenarios.")
        n_scenarios = _check_int(n_scenarios, "n_scenarios", min_value=1)
        alpha = _check_real_scalar(alpha, "alpha")
        if not (0.0 < alpha <= 1.0):
            raise ValidationError("alpha must be finite and lie in (0, 1].")
        if seed is not None:
            seed = _check_int(seed, "seed", min_value=0)
        if anchor_asset is not None and (
            isinstance(anchor_asset, bool)
            or not isinstance(anchor_asset, (int, np.integer))
            or not (0 <= int(anchor_asset) < self.config.n_assets)
        ):
            raise ValidationError(f"anchor_asset must be in [0, {self.config.n_assets - 1}].")
        pool_n = max(n_scenarios * int(math.ceil(4.0 / max(alpha, 1e-3))), 2048)
        u_pool = self.sample_uniform(pool_n, seed=seed)
        if anchor_asset is not None:
            mask = u_pool[:, anchor_asset] <= alpha
        else:
            # Equal-weight joint tail event: lowest alpha quantile of mean uniform rank
            avg_u = np.mean(u_pool, axis=1)
            thresh = float(np.quantile(avg_u, alpha))
            mask = avg_u <= thresh
        u_stress = u_pool[mask]
        if u_stress.shape[0] < n_scenarios:
            key = u_pool[:, anchor_asset] if anchor_asset is not None else np.mean(u_pool, axis=1)
            order = np.argsort(key)
            u_stress = u_pool[order[:n_scenarios]]
        else:
            u_stress = u_stress[:n_scenarios]

        # Invert empirical marginals via piecewise-linear quantile interpolation
        n_hist, d = self._sorted_marginals.shape
        grid = np.linspace(1.0 / (n_hist + 1.0), n_hist / (n_hist + 1.0), n_hist)
        out = np.empty((n_scenarios, d), dtype=np.float64)
        for j in range(d):
            out[:, j] = np.interp(u_stress[:, j], grid, self._sorted_marginals[:, j])
        return out


__all__ = [
    "CopulaFitResult",
    "QuantumCopulaConfig",
    "QuantumCopulaPlan",
]
