"""Warm-Start CVaR-QAOA and Recursive QAOA (RQAOA) for cardinality-constrained portfolio
optimization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._random import resolve_seed
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.parameters import real
from .quantum import CardinalityProblem


@dataclass(frozen=True)
class WarmStartState:
    """Continuous-relaxation warm-start solution and RY initialization angles."""

    relaxed_weights: np.ndarray
    clipped_weights: np.ndarray
    angles_ry: np.ndarray
    relaxed_objective: float


@dataclass(frozen=True)
class WSCAOQAResult:
    """Result of Warm-Start CVaR-QAOA optimization."""

    best_bitstring: tuple[int, ...]
    best_objective: float
    cvar_energy: float
    gammas: np.ndarray
    betas: np.ndarray
    feasible_probability: float
    warm_start: WarmStartState

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return tuple(i for i, b in enumerate(self.best_bitstring) if b == 1)

    def summary(self) -> str:
        return (
            f"CardinalitySelection(selected={self.selected_indices}, "
            f"objective={self.best_objective:.6f}, feasible_prob={self.feasible_probability:.4f})"
        )


@dataclass(frozen=True)
class RQAOAResult:
    """Result of Recursive QAOA variable elimination."""

    bitstring: tuple[int, ...]
    objective: float
    eliminations: tuple[tuple[int, int, int], ...]  # (kept_var, eliminated_var, sign)
    feasible: bool

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return tuple(i for i, b in enumerate(self.bitstring) if b == 1)

    def summary(self) -> str:
        return (
            f"CardinalitySelection(selected={self.selected_indices}, "
            f"objective={self.objective:.6f}, feasible={self.feasible})"
        )


@dataclass(frozen=True)
class CardinalityPortfolioResult:
    """Quant-native result for cardinality-constrained portfolio optimization."""

    weights: np.ndarray
    selected_assets: tuple[int, ...]
    expected_return: float
    volatility: float
    sharpe: float
    cvar_95: float
    effective_n: float
    cardinality: int

    def summary(self) -> str:
        return (
            f"CardinalityPortfolioResult(selected_assets={self.selected_assets}, "
            f"expected_return={self.expected_return:.6f}, volatility={self.volatility:.6f}, "
            f"sharpe={self.sharpe:.3f}, cvar_95={self.cvar_95:.6f}, "
            f"effective_n={self.effective_n:.2f})"
        )


def _ising_cost_diagonal_vec(
    h: np.ndarray,
    j_sym: np.ndarray,
    offset: float = 0.0,
    *,
    lsb: bool = True,
) -> np.ndarray:
    """Exact O(2^n) bit-doubling Ising diagonal offset + sum_i h_i s_i + sum_{i<j} J_{ij} s_i s_j.

    Uses 4 * 2^n additions/subtractions with zero multiplications and a single 2^(n-1) scratch
    buffer.
    When ``lsb=True``, spin ``k`` corresponds to bit ``k`` (little-endian).
    When ``lsb=False``, spin ``q`` corresponds to bit ``n - 1 - q`` (big-endian / statevector
    order).
    """
    n = int(h.shape[0])
    dim = 1 << n
    out = np.empty(dim, dtype=np.float64)
    out[0] = float(offset)
    if n == 1:
        h0 = float(h[0])
        out[0] = float(offset) + h0
        out[1] = float(offset) - h0
        return out

    f = np.empty(1 << (n - 1), dtype=np.float64)
    if lsb:
        for k in range(n):
            f[0] = float(h[k])
            for i in range(k):
                step = 1 << i
                j_ik = float(j_sym[i, k])
                if j_ik != 0.0:
                    f[step : step << 1] = f[:step] - j_ik
                    f[:step] += j_ik
                else:
                    f[step : step << 1] = f[:step]
            half = 1 << k
            out[half : half << 1] = out[:half] - f[:half]
            out[:half] += f[:half]
    else:
        for m in range(n):
            v = n - 1 - m
            f[0] = float(h[v])
            for r in range(m):
                u = n - 1 - r
                step = 1 << r
                j_vu = float(j_sym[v, u])
                if j_vu != 0.0:
                    f[step : step << 1] = f[:step] - j_vu
                    f[:step] += j_vu
                else:
                    f[step : step << 1] = f[:step]
            half = 1 << m
            out[half : half << 1] = out[:half] - f[:half]
            out[:half] += f[:half]
    return out


def _qubo_energies_msb(Q: np.ndarray, b: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Exact O(2^n) bit-doubling QUBO diagonal x^T Q x + b^T x + offset in MSB-first bit order."""
    n = int(b.shape[0])
    q_sym = 0.5 * (Q + Q.T)
    diag = b + np.diag(q_sym)
    two_q = 2.0 * q_sym
    dim = 1 << n
    out = np.empty(dim, dtype=np.float64)
    out[0] = float(offset)
    if n == 1:
        out[1] = float(offset) + float(diag[0])
        return out

    g = np.empty(1 << (n - 1), dtype=np.float64)
    for m in range(n):
        v = n - 1 - m
        g[0] = float(diag[v])
        for r in range(m):
            u = n - 1 - r
            step = 1 << r
            w_vu = float(two_q[v, u])
            if w_vu != 0.0:
                g[step : step << 1] = g[:step] + w_vu
            else:
                g[step : step << 1] = g[:step]
        half = 1 << m
        out[half : half << 1] = out[:half] + g[:half]
    return out


def _popcounts_uint8(n: int) -> np.ndarray:
    """Exact O(2^n) bit-doubling Hamming weights for integers in [0, 2^n)."""
    pc = np.empty(1 << n, dtype=np.uint8)
    pc[0] = 0
    for m in range(n):
        half = 1 << m
        pc[half : half << 1] = pc[:half] + 1
    return pc


def _linear_bit_sums_msb(weights: Sequence[int], offset: int) -> np.ndarray:
    """Exact O(2^m) bit-doubling evaluation of offset + sum_q weights[q] * x_q (MSB-first)."""
    m = len(weights)
    out = np.empty(1 << m, dtype=np.int64)
    out[0] = int(offset)
    for step_idx in range(m):
        w = int(weights[m - 1 - step_idx])
        half = 1 << step_idx
        if w != 0:
            out[half : half << 1] = out[:half] + w
        else:
            out[half : half << 1] = out[:half]
    return out


def _sorted_tail_contribution(energies, probs, remaining, mass):
    """Tail contribution scaled before multiplication, including tiny alpha."""
    cumulative = np.cumsum(probs)
    cutoff = int(np.searchsorted(cumulative, remaining, side="left"))
    if cutoff == len(probs):
        return float(np.dot(probs / mass, energies))
    previous = float(cumulative[cutoff - 1]) if cutoff else 0.0
    last = min(float(probs[cutoff]), max(remaining - previous, 0.0))
    return float(np.dot(probs[:cutoff] / mass, energies[:cutoff])) + (last / mass) * float(
        energies[cutoff]
    )


def _weighted_cvar_partition(energies: np.ndarray, probs: np.ndarray, alpha: float) -> float:
    """Weighted CVaR tail mean via value-pivot partition selection."""
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError("CVaR requires finite positive probability mass.")
    mass = min(float(alpha), total)
    if not math.isfinite(mass) or mass <= 0:
        raise ValidationError("CVaR tail mass must be finite and positive.")
    c_cur = energies
    p_cur = probs
    rem = mass
    weighted = 0.0

    first_pass = True
    while c_cur.size > 64 and rem > 0.0:
        if first_pass and rem < 0.35:
            k = min(c_cur.size - 1, max(1, int(c_cur.size * min(0.5, max(0.05, 1.5 * rem)))))
        else:
            k = c_cur.size >> 1
        first_pass = False
        piv = float(np.partition(c_cur, k)[k])
        lt = c_cur < piv
        p_lt = float(np.sum(p_cur[lt]))
        if p_lt >= rem:
            c_cur = c_cur[lt]
            p_cur = p_cur[lt]
        else:
            if p_lt > 0.0:
                weighted += float(np.dot(p_cur[lt] / mass, c_cur[lt]))
                rem -= p_lt
            eq = c_cur == piv
            p_eq = float(np.sum(p_cur[eq]))
            if p_eq >= rem:
                weighted += (rem / mass) * piv
                rem = 0.0
                break
            if p_eq > 0.0:
                weighted += (p_eq / mass) * piv
                rem -= p_eq
            gt = c_cur > piv
            c_cur = c_cur[gt]
            p_cur = p_cur[gt]

    if rem > 0.0 and c_cur.size > 0:
        order = np.argsort(c_cur)
        weighted += _sorted_tail_contribution(c_cur[order], p_cur[order], rem, mass)
    return weighted


def _apply_rx_layer(psi: np.ndarray, n_q: int, beta: float, tmp: np.ndarray | None = None) -> None:
    """Apply exp(-i * beta * sum_j X_j) in-place using 3D contiguous butterfly slices."""
    cb = math.cos(beta)
    isb = -1j * math.sin(beta)
    for axis in range(n_q):
        view = psi.reshape(1 << axis, 2, 1 << (n_q - 1 - axis))
        p0 = view[:, 0, :].copy()
        p1 = view[:, 1, :].copy()
        view[:, 0, :] = cb * p0 + isb * p1
        view[:, 1, :] = cb * p1 + isb * p0


def _apply_warm_start_mixer(
    psi: np.ndarray,
    n_q: int,
    beta: float,
    cos_th: np.ndarray,
    sin_th: np.ndarray,
    tmp: np.ndarray | None = None,
) -> None:
    """Apply fused warm-start mixer prod_q [ry(-th_q) rz(-2*beta) ry(th_q)] in-place."""
    cb = math.cos(beta)
    sb = math.sin(beta)
    for axis in range(n_q):
        u00 = complex(cb, sb * float(cos_th[axis]))
        u11 = complex(cb, -sb * float(cos_th[axis]))
        u01 = complex(0.0, sb * float(sin_th[axis]))
        view = psi.reshape(1 << axis, 2, 1 << (n_q - 1 - axis))
        p0 = view[:, 0, :].copy()
        p1 = view[:, 1, :].copy()
        view[:, 0, :] = u00 * p0 + u01 * p1
        view[:, 1, :] = u01 * p0 + u11 * p1


def _apply_xy_mixer(psi: np.ndarray, n_q: int, beta: float, tmp: np.ndarray | None = None) -> None:
    """Apply ring XY mixer prod_q [rxx(beta, q, nxt) ryy(beta, q, nxt)] in-place."""
    if n_q < 2:
        return
    cb = math.cos(beta)
    isb = -1j * math.sin(beta)
    for q in range(n_q):
        nxt = (q + 1) % n_q
        if q == nxt:
            continue
        lo, hi = (q, nxt) if q < nxt else (nxt, q)
        view = psi.reshape(1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (n_q - 1 - hi))
        a = view[:, 0, :, 1, :].copy()
        b_amp = view[:, 1, :, 0, :].copy()
        view[:, 0, :, 1, :] = cb * a + isb * b_amp
        view[:, 1, :, 0, :] = cb * b_amp + isb * a


def _project_capped_simplex(v: np.ndarray, k: float) -> np.ndarray:
    """Exact projection onto {c in [0, 1]^N : sum(c) = k} via vectorized breakpoint scan."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.shape[0]
    if k <= 0.0:
        return np.zeros(n, dtype=np.float64)
    if k >= n:
        return np.ones(n, dtype=np.float64)
    kinks = np.empty(2 * n, dtype=np.float64)
    kinks[:n] = v - 1.0
    kinks[n:] = v
    order = np.argsort(kinks)
    t = kinks[order]
    deltas = np.where(order < n, -1.0, 1.0)
    slopes = np.cumsum(deltas[:-1])
    s_vals = np.empty(2 * n, dtype=np.float64)
    s_vals[0] = float(n)
    s_vals[1:] = float(n) + np.cumsum(slopes * np.diff(t))
    idx = int(np.searchsorted(-s_vals, -k, side="left"))
    if idx <= 0:
        nu = float(t[0])
    elif idx >= 2 * n:
        nu = float(t[-1])
    else:
        s_lo = float(s_vals[idx - 1])
        s_hi = float(s_vals[idx])
        if abs(s_lo - s_hi) <= 1e-15:
            nu = 0.5 * (float(t[idx - 1]) + float(t[idx]))
        else:
            nu = float(t[idx - 1]) + ((s_lo - k) / (s_lo - s_hi)) * (
                float(t[idx]) - float(t[idx - 1])
            )
    return np.clip(v - nu, 0.0, 1.0)


def warm_start_relaxation(
    problem: CardinalityProblem,
    *,
    eps: float = 0.1,
    max_iter: int = 400,
) -> WarmStartState:
    """Solve convex QP relaxation min_{c in [0,1]^N, 1^T c = K} c^T Q c + b^T c.

    Follows Egger, Marecek & Woerner (Quantum 5, 479, 2021) using accelerated
    projected gradient on the capped simplex and computes regularized warm-start
    angles theta_i = 2 * arcsin(sqrt(clip(c_i*, eps, 1 - eps))).
    """
    if isinstance(eps, (bool, np.bool_)) or not isinstance(
        eps, (int, float, np.integer, np.floating)
    ):
        raise ValidationError("eps must be a finite real number in (0, 0.5).")
    if not np.isfinite(float(eps)) or not (0.0 < float(eps) < 0.5):
        raise ValidationError("eps must lie strictly in (0, 0.5).")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or int(max_iter) < 1
    ):
        raise ValidationError("max_iter must be an integer >= 1.")
    M = np.asarray(problem.matrix, dtype=np.float64)
    b = np.asarray(problem.linear, dtype=np.float64).reshape(-1)
    n = b.shape[0]
    if n < 1 or M.ndim != 2 or M.shape != (n, n):
        raise ValidationError(
            "problem.matrix must be non-empty square (N, N) matching problem.linear."
        )
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(b)) or not np.isfinite(problem.offset):
        raise ValidationError("problem matrix, linear, and offset must be finite.")
    if not (0 <= problem.cardinality <= n):
        raise ValidationError("problem.cardinality must lie in [0, N].")
    Q = 0.5 * (M + M.T)
    k = float(problem.cardinality)
    if n == 1:
        c = np.array([k], dtype=np.float64)
        obj = float(c @ Q @ c + b @ c + problem.offset)
        clipped = np.clip(c, eps, 1.0 - eps)
        angles = 2.0 * np.arcsin(np.sqrt(clipped))
        return WarmStartState(
            relaxed_weights=c,
            clipped_weights=clipped,
            angles_ry=angles,
            relaxed_objective=obj,
        )

    # Shift Q to PSD for convex relaxation without changing binary objective
    # (on binary x_i^2 = x_i, adding lambda I shifts linear term by -lambda).
    eigs = np.linalg.eigvalsh(Q)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    if min_eig < 0.0:
        shift = -min_eig + 1e-6
        Q_cvx = Q + shift * np.eye(n, dtype=np.float64)
        b_cvx = b - shift * np.ones(n, dtype=np.float64)
        max_eig += shift
    else:
        Q_cvx = Q
        b_cvx = b

    lipschitz = 2.0 * max_eig + 1e-8
    step = 1.0 / lipschitz

    c = np.full(n, k / n, dtype=np.float64)
    y = c.copy()
    t_nes = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (Q_cvx @ y) + b_cvx
        c_next = _project_capped_simplex(y - step * grad, k)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nes * t_nes))
        y = c_next + ((t_nes - 1.0) / t_next) * (c_next - c)
        if np.linalg.norm(c_next - c) < 1e-10:
            c = c_next
            break
        c = c_next
        t_nes = t_next

    obj = float(c @ Q @ c + b @ c + problem.offset)
    clipped = np.clip(c, eps, 1.0 - eps)
    angles = 2.0 * np.arcsin(np.sqrt(clipped))
    return WarmStartState(
        relaxed_weights=c,
        clipped_weights=clipped,
        angles_ry=angles,
        relaxed_objective=obj,
    )


def _qubo_to_ising(
    Q: np.ndarray, b: np.ndarray, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert min x^T Q x + b^T x + offset (x in {0,1}^N) to Ising sum h_i Z_i + sum_{i<j} J_ij
    Z_i Z_j + C.
    """
    Q = 0.5 * (Q + Q.T)
    # x_i = (1 - Z_i) / 2
    # Diagonal terms Q_ii x_i^2 = Q_ii x_i
    diag = np.diag(Q).copy()
    Q_off = Q - np.diag(diag)
    b_eff = b + diag
    # Off-diagonal: sum_{i<j} 2 Q_ij x_i x_j = sum_{i<j} (Q_ij / 2)(1 - Z_i - Z_j + Z_i Z_j)
    J = 0.5 * Q_off
    row_sums = np.sum(Q_off, axis=1)
    h = -0.5 * (b_eff + row_sums)
    const = float(offset + 0.5 * np.sum(b_eff) + 0.25 * np.sum(Q_off))
    return h, J, const


class WarmStartCVaRQAOAPlan:
    """Warm-Start CVaR-QAOA with Trotterized adiabatic initialization and XY/WS mixers."""

    def __init__(
        self,
        problem: CardinalityProblem,
        *,
        depth: int = 2,
        cvar_alpha: float = 0.15,
        mixer: Literal["warm_start", "xy"] = "warm_start",
        penalty_weight: float | None = None,
        eps: float = 0.1,
    ) -> None:
        if (
            isinstance(depth, (bool, np.bool_))
            or not isinstance(depth, (int, np.integer))
            or int(depth) < 1
        ):
            raise ValidationError("depth must be an integer >= 1.")
        if (
            isinstance(cvar_alpha, (bool, np.bool_))
            or not isinstance(cvar_alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(float(cvar_alpha))
            or not (0.0 < float(cvar_alpha) <= 1.0)
        ):
            raise ValidationError("cvar_alpha must lie in (0, 1].")
        if mixer not in {"warm_start", "xy"}:
            raise ValidationError("mixer must be 'warm_start' or 'xy'.")
        if penalty_weight is not None and (
            isinstance(penalty_weight, (bool, np.bool_))
            or not isinstance(penalty_weight, (int, float, np.integer, np.floating))
            or not np.isfinite(float(penalty_weight))
            or float(penalty_weight) < 0.0
        ):
            raise ValidationError("penalty_weight must be finite and non-negative.")
        self.problem = problem
        self.depth = int(depth)
        self.cvar_alpha = float(cvar_alpha)
        self.mixer = mixer
        self.eps = float(eps)
        self.warm_start = warm_start_relaxation(problem, eps=eps)

        Q = np.asarray(problem.matrix, dtype=np.float64)
        b = np.asarray(problem.linear, dtype=np.float64)
        n = b.shape[0]
        k = problem.cardinality
        # Add soft cardinality penalty for warm_start mixer (XY preserves Hamming weight)
        if mixer == "warm_start":
            scale = float(np.max(np.abs(Q)) + np.max(np.abs(b)) + 1.0)
            lam = (2.0 * scale) if penalty_weight is None else float(penalty_weight)
            Q_pen = Q + lam * np.ones((n, n), dtype=np.float64)
            b_pen = b - 2.0 * lam * k * np.ones(n, dtype=np.float64)
            off_pen = problem.offset + lam * k * k
        else:
            Q_pen, b_pen, off_pen = Q, b, problem.offset
        h, J, _ = _qubo_to_ising(Q_pen, b_pen, off_pen)
        # Normalize Ising Hamiltonian to prevent phase aliasing
        norm = max(
            float(np.max(np.abs(h))) if h.size else 1.0,
            float(np.max(np.abs(J))) if J.size else 1.0,
        )
        norm = norm if norm > 0 else 1.0
        self._h = h / norm
        self._J = J / norm
        self._num_qubits = n
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            max_memory_mb=problem.max_memory_mb,
            label="WS-CVaR-QAOA statevector",
        )
        self._raw_energies = _qubo_energies_msb(Q, b, problem.offset)
        self._feasible_mask = _popcounts_uint8(n) == int(k)
        self._feas_indices = np.flatnonzero(self._feasible_mask)
        self._ising_diag = _ising_cost_diagonal_vec(self._h, self._J, 0.0, lsb=False)
        self._cos_angles = np.cos(self.warm_start.angles_ry)
        self._sin_angles = np.sin(self.warm_start.angles_ry)
        if mixer == "warm_start":
            psi0 = np.array([1.0], dtype=np.complex128)
            for q in range(n):
                half_th = 0.5 * float(self.warm_start.angles_ry[q])
                psi0 = np.kron(
                    psi0, np.array([math.cos(half_th), math.sin(half_th)], dtype=np.complex128)
                )
            self._init_state = np.ascontiguousarray(psi0)
        else:
            self._init_state = np.zeros(1 << n, dtype=np.complex128)
            top_k = np.argsort(-self.warm_start.relaxed_weights)[: self.problem.cardinality]
            idx0 = 0
            for q in top_k:
                idx0 |= 1 << (n - 1 - int(q))
            self._init_state[idx0] = 1.0
        if np.any(~self._feasible_mask):
            feas_max = float(np.max(self._raw_energies[self._feasible_mask]))
            infeas_min = float(np.min(self._raw_energies[~self._feasible_mask]))
            penalty = max(0.0, feas_max - infeas_min) + float(np.ptp(self._raw_energies)) + 10.0
            eff_energies = np.where(
                self._feasible_mask, self._raw_energies, self._raw_energies + penalty
            )
        else:
            eff_energies = self._raw_energies
        self._eff_order = np.argsort(eff_energies)
        self._sorted_eff_energies = np.ascontiguousarray(eff_energies[self._eff_order])

    @property
    def _bitstrings(self) -> np.ndarray:
        n = self._num_qubits
        return ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.float64)

    def build_circuit(self, gammas: Sequence[float], betas: Sequence[float]) -> Circuit:
        """Build the depth-p WS-QAOA or XY-QAOA circuit."""
        if len(gammas) != len(betas):
            raise ValidationError("gammas and betas must have equal length.")
        n = self._num_qubits
        c = Circuit(n)
        if self.mixer == "warm_start":
            for q in range(n):
                c = c.ry(float(self.warm_start.angles_ry[q]), q)
        else:
            # Initialize computational basis state with top-K relaxed weights (exact Hamming weight
            # K)
            top_k = np.argsort(-self.warm_start.relaxed_weights)[: self.problem.cardinality]
            for q in top_k:
                c = c.x(int(q))

        for gamma, beta in zip(gammas, betas, strict=False):
            g = float(gamma)
            b = float(beta)
            # Cost unitary exp(-i gamma H_C)
            for q in range(n):
                if self._h[q] != 0.0:
                    c = c.rz(2.0 * g * float(self._h[q]), q)
            for i in range(n):
                for j in range(i + 1, n):
                    if self._J[i, j] != 0.0:
                        c = c.rzz(2.0 * g * float(self._J[i, j]), i, j)
            # Mixer unitary
            if self.mixer == "warm_start":
                for q in range(n):
                    th = float(self.warm_start.angles_ry[q])
                    c = c.ry(-th, q).rz(-2.0 * b, q).ry(th, q)
            else:
                # Ring XY mixer preserving Hamming weight exactly
                for q in range(n):
                    nxt = (q + 1) % n
                    if q != nxt:
                        c = c.rxx(b, q, nxt).ryy(b, q, nxt)
        return c

    def cvar_energy(
        self, gammas: Sequence[float], betas: Sequence[float]
    ) -> tuple[float, np.ndarray]:
        """Evaluate exact statevector CVaR_alpha tail energy over feasible bitstrings."""
        if len(gammas) != len(betas):
            raise ValidationError("gammas and betas must have equal length.")
        n = self._num_qubits
        psi = self._init_state.copy()
        dim = psi.shape[0]
        if self.mixer == "warm_start":
            tmp = np.empty(dim >> 1, dtype=np.complex128) if dim >= 2 else None
        else:
            tmp = np.empty(dim >> 2, dtype=np.complex128) if dim >= 4 else None
        for gamma, beta in zip(gammas, betas, strict=False):
            g = float(gamma)
            b = float(beta)
            if g != 0.0:
                psi *= np.exp(-1j * g * self._ising_diag)
            if b != 0.0:
                if self.mixer == "warm_start":
                    _apply_warm_start_mixer(psi, n, b, self._cos_angles, self._sin_angles, tmp)
                else:
                    _apply_xy_mixer(psi, n, b, tmp)
        probs = psi.real * psi.real + psi.imag * psi.imag
        sorted_p = probs[self._eff_order]
        total = float(np.sum(sorted_p))
        if not math.isfinite(total) or total <= 0:
            raise ValidationError("QAOA state has no finite positive probability mass.")
        mass = min(self.cvar_alpha, total)
        return _sorted_tail_contribution(self._sorted_eff_energies, sorted_p, mass, mass), probs

    def solve(self, *, max_evals: int = 40, min_probability: float | None = None) -> WSCAOQAResult:
        """Optimize QAOA angles, then decode only feasible states with positive mass.

        The default chooses the most probable feasible state (exact objective
        breaks ties). An explicit min_probability selects the lowest-cost state
        above that absolute probability threshold; zero-mass states never qualify.
        """
        if min_probability is not None:
            min_probability = real(min_probability)
            if not 0 <= min_probability <= 1:
                raise ValidationError("min_probability must lie in [0, 1].")
        if (
            isinstance(max_evals, (bool, np.bool_))
            or not isinstance(max_evals, (int, np.integer))
            or int(max_evals) < 1
        ):
            raise ValidationError("max_evals must be an integer >= 1.")
        p = self.depth
        dt = 0.6
        gammas = np.array([((layer + 0.5) / p) * dt for layer in range(p)], dtype=np.float64)
        betas = np.array([(1.0 - (layer + 0.5) / p) * dt for layer in range(p)], dtype=np.float64)
        best_val, best_probs = self.cvar_energy(gammas, betas)

        # Deterministic Nelder-Mead / coordinate pattern search (zero external optimizer dependency)
        params = np.concatenate([gammas, betas])
        step = 0.25
        evals = 1
        while evals < max_evals and step > 1e-3:
            improved = False
            for idx in range(len(params)):
                for sign in (1.0, -1.0):
                    if evals >= max_evals:
                        break
                    cand = params.copy()
                    cand[idx] += sign * step
                    val, probs = self.cvar_energy(cand[:p], cand[p:])
                    evals += 1
                    if val < best_val - 1e-10:
                        best_val = val
                        best_probs = probs
                        params = cand
                        improved = True
                        break
            if not improved:
                step *= 0.5

        feas_indices = self._feas_indices
        feas_probs = best_probs[feas_indices]
        feas_total = float(np.sum(feas_probs))
        if not math.isfinite(feas_total) or feas_total <= 0:
            raise ValidationError("QAOA state has no feasible probability mass.")
        if min_probability is None:
            supported = feas_indices[feas_probs == feas_probs.max()]
        else:
            supported = feas_indices[(feas_probs > 0.0) & (feas_probs >= min_probability)]
            if not supported.size:
                raise ValidationError("No feasible QAOA outcome meets min_probability.")
        n = self._num_qubits

        best_idx = int(supported[np.argmin(self._raw_energies[supported])])
        best_bits = tuple((best_idx >> (n - 1 - q)) & 1 for q in range(n))
        # Independently recompute the objective and check hard cardinality
        # for the selected outcome, rather than returning its cached energy.
        best_objective = self.problem.cost(best_bits)
        return WSCAOQAResult(
            best_bitstring=best_bits,
            best_objective=best_objective,
            cvar_energy=float(best_val),
            gammas=params[:p],
            betas=params[p:],
            feasible_probability=feas_total,
            warm_start=self.warm_start,
        )


def _qaoa_layer_correlations(
    h: np.ndarray, j: np.ndarray, gamma: float, beta: float, *, max_memory_mb: float
) -> np.ndarray:
    """Exact one-layer ZZ correlations on an arbitrary Ising graph."""
    from ..compute.kernel import resolve_memory_budget_bytes

    n = h.size
    budget = resolve_memory_budget_bytes(max_memory_mb)
    available = budget - 3 * n * n * 8
    if available < 8 * n * 4:
        raise ResourceError("Exact QAOA correlations exceed the current memory budget.")
    chunk = max(1, available // (8 * n * 4))
    phase = (2.0 * gamma) * j
    np.fill_diagonal(phase, 0.0)
    field = (2.0 * gamma) * h
    cs = math.cos(2.0 * beta) * math.sin(2.0 * beta)
    ss = math.sin(2.0 * beta) ** 2
    # Mixed ZY/YZ terms use products excluding a single coupling.
    # Prefix/suffix products are valid even when cos(angle) is zero.
    excluded = np.empty_like(phase)
    for i, row in enumerate(phase):
        c = np.cos(row)
        excluded[i, 0] = 1.0
        np.cumprod(c[:-1], out=excluded[i, 1:])
        if n > 1:
            excluded[i, :-1] *= np.cumprod(c[:0:-1])[::-1]
    corr = np.eye(n)
    field_cos = np.cos(field)
    for i in range(n - 1):
        for first in range(i + 1, n, chunk):
            peers = np.arange(first, min(first + chunk, n))
            mixed = np.sin(phase[i, peers]) * (
                field_cos[i] * excluded[i, peers] + field_cos[peers] * excluded[peers, i]
            )
            # YY terms depend on the summed/differenced coupling rows,
            # omitting both measured spins. Process pairs in budgeted tiles.
            plus = phase[peers] + phase[i]
            plus[:, i] = 0.0
            plus[np.arange(peers.size), peers] = 0.0
            np.cos(plus, out=plus)
            product_plus = plus.prod(axis=1)
            del plus
            minus = phase[i] - phase[peers]
            minus[:, i] = 0.0
            minus[np.arange(peers.size), peers] = 0.0
            np.cos(minus, out=minus)
            yy = 0.5 * (
                np.cos(field[i] - field[peers]) * minus.prod(axis=1)
                - np.cos(field[i] + field[peers]) * product_plus
            )
            values = cs * mixed + ss * yy
            corr[i, peers] = values
            corr[peers, i] = values
    return np.clip(corr, -1.0, 1.0, out=corr)


def _qaoa_circuit_correlations(
    h: np.ndarray, j: np.ndarray, gammas: np.ndarray, betas: np.ndarray, *, max_memory_mb: float
) -> np.ndarray:
    if gammas.size == 1:
        return _qaoa_layer_correlations(
            h, j, float(gammas[0]), float(betas[0]), max_memory_mb=max_memory_mb
        )
    from ..compute.kernel import check_qubit_memory_budget

    n = int(h.size)
    check_qubit_memory_budget(
        n, itemsize=16, copies=5, max_memory_mb=max_memory_mb, label="Multi-layer QAOA correlations"
    )
    energies = _ising_cost_diagonal_vec(h, j, lsb=False)
    psi = np.full(1 << n, 1.0 / math.sqrt(1 << n), dtype=np.complex128)
    for gamma, beta in zip(gammas, betas, strict=True):
        psi *= np.exp(-1j * gamma * energies)
        _apply_rx_layer(psi, n, float(beta))
    # Walsh transform computes spin-product expectations without a 2^n by n bit table.
    probs = psi.real**2 + psi.imag**2
    del psi, energies
    for bit in range(n):
        rows = probs.reshape(-1, 2, 1 << bit)
        a, b = rows[:, 0].copy(), rows[:, 1].copy()
        rows[:, 0] = a + b
        rows[:, 1] = a - b
    corr = np.eye(n)
    for i in range(n - 1):
        for j_idx in range(i + 1, n):
            mask = (1 << (n - 1 - i)) | (1 << (n - 1 - j_idx))
            corr[i, j_idx] = corr[j_idx, i] = probs[mask]
    return np.clip(corr, -1.0, 1.0, out=corr)


def _qaoa_angles(values: Sequence[float] | None, depth: int, default: float) -> np.ndarray:
    if values is None:
        return np.full(depth, default, dtype=np.float64)
    raw = np.asarray(values)
    if raw.shape != (depth,) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValidationError("QAOA angles must be a finite real vector of length depth.")
    return raw.astype(np.float64)


def _exact_search_budget(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValidationError("max_exact_states must be a positive integer or None.")
    return int(value)


def _auto_cardinality_selection(
    problem: CardinalityProblem,
    max_exact_states: int | None,
    *,
    rqaoa_options=None,
    rqaoa_solve_options=None,
) -> tuple[np.ndarray, str]:
    """Route by the feasible search space rather than the number of assets."""
    if (
        max_exact_states is None
        or math.comb(problem.num_assets, problem.cardinality) <= max_exact_states
    ):
        return problem.exact(max_states=max_exact_states).selection, "cardinality_exact"
    result = RecursiveQAOAPlan(problem, **(rqaoa_options or {})).solve(
        **(rqaoa_solve_options or {})
    )
    return np.asarray(result.bitstring, dtype=np.int64), "cardinality_rqaoa"


def _reduced_cardinality_mask(
    h: np.ndarray,
    j: np.ndarray,
    weights: Sequence[int],
    offset: int,
    target: int,
    max_memory_mb: float,
) -> int:
    """Find the exact feasible reduced optimum, streaming if dense tables do not fit."""
    from ..compute.kernel import check_qubit_memory_budget

    n = len(weights)
    try:
        check_qubit_memory_budget(
            n, itemsize=8, copies=6, max_memory_mb=max_memory_mb, label="Reduced cardinality search"
        )
    except ResourceError:
        # A suffix subset-sum bitset describes attainable signed weights.
        # Traverse only feasible prefixes; no exponential state table is needed.
        minimum = [0] * (n + 1)
        reachable = [1] * (n + 1)
        for i in range(n - 1, -1, -1):
            w = int(weights[i])
            minimum[i] = minimum[i + 1] + min(w, 0)
            tail = reachable[i + 1]
            reachable[i] = tail | (tail << abs(w))
        stack = [(0, target - offset, 0)]
        best_mask, best_value = None, math.inf
        spins = np.empty(n, dtype=np.float64)
        while stack:
            i, remaining, mask = stack.pop()
            pos = remaining - minimum[i]
            if pos < 0 or pos >= reachable[i].bit_length() or not (reachable[i] >> pos) & 1:
                continue
            if i == n:
                for q in range(n):
                    spins[q] = 1 - 2 * ((mask >> (n - 1 - q)) & 1)
                cost = float(h @ spins + 0.5 * (spins @ j @ spins))
                if best_mask is None or cost < best_value:
                    best_mask, best_value = mask, cost
                continue
            stack.append((i + 1, remaining - int(weights[i]), (mask << 1) | 1))
            stack.append((i + 1, remaining, mask << 1))
        if best_mask is None:
            raise ValidationError(
                "Reduced cardinality constraint has no feasible selection."
            ) from None
        return best_mask
    # Do not include an irrelevant constant that could erase small differences.
    energies = _ising_cost_diagonal_vec(h, j, lsb=False)
    card_vals = _linear_bit_sums_msb(weights, offset)
    feasible = np.flatnonzero(card_vals == target)
    if not feasible.size:
        raise ValidationError("Reduced cardinality constraint has no feasible selection.")
    return int(feasible[int(np.argmin(energies[feasible]))])


class RecursiveQAOAPlan:
    """Recursive QAOA with exact circuit correlations at every admitted width.

    A single layer uses polynomial Ising contractions; deeper circuits use
    budget-checked statevectors. Supply gamma/beta schedules to solve.
    The legacy CVaR parameter is retained for API compatibility; correlations
    are ordinary quantum expectations rather than tail-conditioned scores.
    """

    def __init__(
        self,
        problem: CardinalityProblem,
        *,
        cutoff_size: int = 6,
        depth: int = 1,
        cvar_alpha: float = 0.2,
    ) -> None:
        if (
            isinstance(cutoff_size, (bool, np.bool_))
            or not isinstance(cutoff_size, (int, np.integer))
            or int(cutoff_size) < 2
        ):
            raise ValidationError("cutoff_size must be an integer >= 2.")
        if (
            isinstance(depth, (bool, np.bool_))
            or not isinstance(depth, (int, np.integer))
            or int(depth) < 1
        ):
            raise ValidationError("depth must be an integer >= 1.")
        if (
            isinstance(cvar_alpha, (bool, np.bool_))
            or not isinstance(cvar_alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(float(cvar_alpha))
            or not (0.0 < float(cvar_alpha) <= 1.0)
        ):
            raise ValidationError("cvar_alpha must lie in (0, 1].")
        self.problem = problem
        self.cutoff_size = int(cutoff_size)
        self.depth = int(depth)
        self.cvar_alpha = float(cvar_alpha)

    def solve(
        self, *, gammas: Sequence[float] | None = None, betas: Sequence[float] | None = None
    ) -> RQAOAResult:
        gamma_schedule = _qaoa_angles(gammas, self.depth, 0.45)
        beta_schedule = _qaoa_angles(betas, self.depth, 0.35)
        Q = np.asarray(self.problem.matrix, dtype=np.float64)
        b = np.asarray(self.problem.linear, dtype=np.float64).reshape(-1)
        n = b.shape[0]
        k_target = int(self.problem.cardinality)
        if n < 1 or Q.ndim != 2 or Q.shape != (n, n):
            raise ValidationError(
                "problem.matrix must be non-empty square (N, N) matching problem.linear."
            )
        if (
            not np.all(np.isfinite(Q))
            or not np.all(np.isfinite(b))
            or not np.isfinite(self.problem.offset)
        ):
            raise ValidationError("problem matrix, linear, and offset must be finite.")
        if not (0 <= k_target <= n):
            raise ValidationError("problem.cardinality must lie in [0, N].")

        if n <= self.cutoff_size or k_target in (0, n):
            selection = self.problem.exact()
            return RQAOAResult(
                bitstring=tuple(int(v) for v in selection.selection),
                objective=selection.cost,
                eliminations=(),
                feasible=True,
            )

        # Track Ising model on active variables + linear cardinality constraint sum w_i x_i = k_rem
        h, J, _ = _qubo_to_ising(Q, b, self.problem.offset)
        active_vars = list(range(n))
        # Each active variable i represents a set of original variables with parity:
        # original x_u = x_rep if parity == +1 else (1 - x_rep).
        # So sum_{u in group} x_u = weight_i * x_rep + offset_i.
        card_weights = [1] * n
        card_offset = 0
        eliminations: list[tuple[int, int, int]] = []

        while len(active_vars) > self.cutoff_size:
            m = len(active_vars)
            norm = max(float(np.max(np.abs(h))), float(np.max(np.abs(J))), 1e-12)
            corr = _qaoa_circuit_correlations(
                h / norm,
                J / norm,
                gamma_schedule,
                beta_schedule,
                max_memory_mb=self.problem.max_memory_mb,
            )

            def _card_feasible(weights_list: list[int], offset_val: int) -> bool:
                shift = sum(abs(w) for w in weights_list) + abs(offset_val) + abs(k_target) + 1
                reachable = 1 << (offset_val + shift)
                for w in weights_list:
                    if w > 0:
                        reachable |= reachable << w
                    elif w < 0:
                        reachable |= reachable >> (-w)
                return bool((reachable >> (k_target + shift)) & 1)

            tri_i, tri_j = np.triu_indices(m, k=1)
            pair_order = np.argsort(-np.abs(corr[tri_i, tri_j]))
            chosen_elim = None
            for p_idx in pair_order:
                cand_i, cand_j = int(tri_i[p_idx]), int(tri_j[p_idx])
                pref_sign = 1 if corr[cand_i, cand_j] >= 0.0 else -1
                for cand_sign in (pref_sign, -pref_sign):
                    new_w = card_weights.copy()
                    new_off = card_offset
                    if cand_sign == 1:
                        new_w[cand_i] += new_w[cand_j]
                    else:
                        new_w[cand_i] -= new_w[cand_j]
                        new_off += new_w[cand_j]
                    del new_w[cand_j]
                    if _card_feasible(new_w, new_off):
                        chosen_elim = (cand_i, cand_j, cand_sign)
                        break
                if chosen_elim is not None:
                    break
            if chosen_elim is None:
                break
            i_pos, j_pos, sign = chosen_elim

            # Eliminate j_pos: Z_j = sign * Z_i
            eliminations.append((active_vars[i_pos], active_vars[j_pos], sign))
            h[i_pos] += sign * h[j_pos]
            for r in range(m):
                if r != i_pos and r != j_pos:
                    J[i_pos, r] += sign * J[j_pos, r]
                    J[r, i_pos] = J[i_pos, r]
            # Update cardinality constraint:
            # If sign == +1: x_j = x_i -> w_i <- w_i + w_j
            # If sign == -1: x_j = 1 - x_i -> w_i <- w_i - w_j, card_offset += w_j
            if sign == 1:
                card_weights[i_pos] += card_weights[j_pos]
            else:
                card_weights[i_pos] -= card_weights[j_pos]
                card_offset += card_weights[j_pos]

            keep = [idx for idx in range(m) if idx != j_pos]
            h = h[keep]
            J = J[np.ix_(keep, keep)]
            active_vars = [active_vars[idx] for idx in keep]
            card_weights = [card_weights[idx] for idx in keep]

        # Exact feasible solve on the reduced instance.
        m = len(active_vars)
        best_mask = _reduced_cardinality_mask(
            h, J, card_weights, card_offset, k_target, self.problem.max_memory_mb
        )
        chosen = np.array([(best_mask >> (m - 1 - q)) & 1 for q in range(m)], dtype=np.int64)
        vals: dict[int, int] = {var: int(chosen[idx]) for idx, var in enumerate(active_vars)}
        for kept_var, elim_var, sign in reversed(eliminations):
            vals[elim_var] = vals[kept_var] if sign == 1 else (1 - vals[kept_var])

        full_x = np.array([vals[i] for i in range(n)], dtype=np.float64)
        obj = float(full_x @ Q @ full_x + b @ full_x + self.problem.offset)
        feas = int(np.sum(full_x)) == k_target
        return RQAOAResult(
            bitstring=tuple(int(v) for v in full_x),
            objective=obj,
            eliminations=tuple(eliminations),
            feasible=feas,
        )


def optimize_cardinality_portfolio(
    returns: np.ndarray | Sequence[Sequence[float]] | None = None,
    *,
    expected_returns: np.ndarray | Sequence[float] | None = None,
    cov: np.ndarray | Sequence[Sequence[float]] | None = None,
    prices: np.ndarray | Sequence[Sequence[float]] | None = None,
    cardinality: int | None = None,
    risk_aversion: float,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    method: Literal["auto", "exact", "warm_start_cvar", "rqaoa"] = "auto",
    seed: int | None = None,
    max_exact_states: int | None = 100_000,
    warm_start_options: Mapping[str, Any] | None = None,
    warm_start_solve_options: Mapping[str, Any] | None = None,
    rqaoa_options: Mapping[str, Any] | None = None,
    rqaoa_solve_options: Mapping[str, Any] | None = None,
    max_weight_iterations: int = 200,
    weight_tolerance: float = 1e-10,
    periods_per_year: float = 252.0,
) -> CardinalityPortfolioResult:
    """Cardinality-constrained portfolio optimizer accepting standard financial inputs.

    Accepts historical ``returns``, ``prices``, or a direct ``cov`` matrix (with optional
    ``expected_returns``), selects a subset of ``cardinality`` assets, and solves
    for simplex-constrained weights respecting ``[min_weight, max_weight]``.
    The automatic method uses exact equal-weight subset selection when the
    number of feasible combinations fits max_exact_states; otherwise it uses
    recursive QAOA. None removes the exact-search work limit. Continuous
    weights are then optimized on the selected support. The plan and solve
    option mappings configure the underlying quantum search methods. Weight
    iterations, convergence tolerance and annualization are independent.
    """
    import math

    if isinstance(risk_aversion, (bool, np.bool_)) or not isinstance(
        risk_aversion, (int, float, np.integer, np.floating)
    ):
        raise ValidationError("risk_aversion must be a finite positive real number.")
    ra = float(risk_aversion)
    if not math.isfinite(ra) or ra <= 0.0:
        raise ValidationError("risk_aversion must be strictly positive and finite.")

    if isinstance(min_weight, (bool, np.bool_)) or isinstance(max_weight, (bool, np.bool_)):
        raise ValidationError("min_weight and max_weight must be real numbers, not booleans.")
    min_w = float(min_weight)
    max_w = float(max_weight)
    if (
        not (math.isfinite(min_w) and math.isfinite(max_w))
        or min_w < 0.0
        or max_w > 1.0
        or min_w > max_w
    ):
        raise ValidationError("Require 0.0 <= min_weight <= max_weight <= 1.0.")

    if not isinstance(method, str) or method not in ("auto", "exact", "warm_start_cvar", "rqaoa"):
        raise ValidationError(
            f"method must be 'auto', 'exact', 'warm_start_cvar', or 'rqaoa'; got {method!r}."
        )
    exact_budget = _exact_search_budget(max_exact_states)
    max_weight_iterations = integer(max_weight_iterations, "max_weight_iterations", 1)
    for label, value in (
        ("weight_tolerance", weight_tolerance),
        ("periods_per_year", periods_per_year),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValidationError(f"{label} must be finite and positive.")
    for options in (
        warm_start_options,
        warm_start_solve_options,
        rqaoa_options,
        rqaoa_solve_options,
    ):
        if options is not None and not isinstance(options, Mapping):
            raise ValidationError("Portfolio solver options must be mappings.")

    if seed is not None:
        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValidationError("seed must be None or a non-negative integer.")

    n_sources = sum(x is not None for x in (returns, cov, prices))
    if n_sources != 1:
        raise ValidationError("Supply exactly one of returns, prices, or cov.")

    r_mat: np.ndarray | None = None
    if prices is not None:
        raw_p = np.asarray(prices)
        if raw_p.dtype == np.bool_ or np.iscomplexobj(raw_p):
            raise ValidationError("prices must be a finite real numeric 2D array.")
        p_arr = np.asarray(raw_p, dtype=np.float64)
        if p_arr.ndim != 2 or p_arr.shape[0] < 3 or p_arr.shape[1] < 1:
            raise ValidationError("prices must have shape (T, N) with T >= 3 and N >= 1.")
        if not np.all(np.isfinite(p_arr)) or np.any(p_arr <= 0.0):
            raise ValidationError("prices must contain only finite strictly positive values.")
        r_mat = np.diff(p_arr, axis=0) / p_arr[:-1]
    elif returns is not None:
        raw_r = np.asarray(returns)
        if raw_r.dtype == np.bool_ or np.iscomplexobj(raw_r):
            raise ValidationError("returns must be a finite real numeric 2D array.")
        r_mat = np.asarray(raw_r, dtype=np.float64)
        if r_mat.ndim != 2 or r_mat.shape[0] < 2 or r_mat.shape[1] < 1:
            raise ValidationError("returns must have shape (T, N) with T >= 2 and N >= 1.")
        if not np.all(np.isfinite(r_mat)):
            raise ValidationError("returns contains NaN or Inf values.")

    if r_mat is not None:
        t_len, n = r_mat.shape
        r_mean = np.mean(r_mat, axis=0)
        rc = r_mat - r_mean
        raw_cov = (rc.T @ rc) / float(t_len - 1)
        raw_cov = 0.5 * (raw_cov + raw_cov.T)
        diag = np.maximum(np.diag(raw_cov), 0.0)
        jitter = max(1e-8, 1e-10 * float(np.mean(diag)))
        cov_mat = 0.9 * raw_cov
        cov_mat[np.arange(n), np.arange(n)] = diag + jitter
        if expected_returns is None:
            mu = r_mean
        else:
            raw_mu = np.asarray(expected_returns)
            if raw_mu.dtype == np.bool_ or np.iscomplexobj(raw_mu):
                raise ValidationError("expected_returns must be a finite real numeric vector.")
            mu = np.asarray(raw_mu, dtype=np.float64).reshape(-1)
            if mu.shape != (n,) or not np.all(np.isfinite(mu)):
                raise ValidationError(f"expected_returns must be a finite vector of length {n}.")
    else:
        raw_c = np.asarray(cov)
        if raw_c.dtype == np.bool_ or np.iscomplexobj(raw_c):
            raise ValidationError("cov must be a finite real symmetric matrix.")
        c_arr = np.asarray(raw_c, dtype=np.float64)
        if c_arr.ndim != 2 or c_arr.shape[0] != c_arr.shape[1] or c_arr.shape[0] < 1:
            raise ValidationError("cov must be a non-empty square (N, N) covariance matrix.")
        if not np.all(np.isfinite(c_arr)):
            raise ValidationError("cov contains NaN or Inf values.")
        if not np.allclose(c_arr, c_arr.T, atol=1e-6, rtol=1e-5):
            raise ValidationError("cov must be symmetric.")
        sym = 0.5 * (c_arr + c_arr.T)
        floor = max(1e-8, 1e-10 * float(np.mean(np.maximum(np.diag(sym), 0.0))))
        cov_mat = None
        if np.all(np.diag(sym) > floor):
            try:
                from scipy.linalg import cho_factor

                shifted = sym.copy()
                shifted.flat[:: sym.shape[0] + 1] -= floor
                cho_factor(shifted, lower=True, check_finite=False)
                cov_mat = sym
            except np.linalg.LinAlgError:
                cov_mat = None
        if cov_mat is None:
            evals, evecs = np.linalg.eigh(sym)
            if float(np.min(evals)) < -1e-6 * max(1.0, float(np.max(np.abs(evals)))):
                raise ValidationError("cov must be positive semi-definite.")
            m_psd = (evecs * np.maximum(evals, floor)[None, :]) @ evecs.T
            cov_mat = 0.5 * (m_psd + m_psd.T)
        n = cov_mat.shape[0]
        if expected_returns is None:
            mu = np.zeros(n, dtype=np.float64)
        else:
            raw_mu = np.asarray(expected_returns)
            if raw_mu.dtype == np.bool_ or np.iscomplexobj(raw_mu):
                raise ValidationError("expected_returns must be a finite real numeric vector.")
            mu = np.asarray(raw_mu, dtype=np.float64).reshape(-1)
            if mu.shape != (n,) or not np.all(np.isfinite(mu)):
                raise ValidationError(f"expected_returns must be a finite vector of length {n}.")

    if cardinality is None:
        k = n
    else:
        if isinstance(cardinality, (bool, np.bool_)) or not isinstance(
            cardinality, (int, np.integer)
        ):
            raise ValidationError("cardinality must be None or a positive integer.")
        k = int(cardinality)
        if k < 1 or k > n:
            raise ValidationError(f"cardinality must be between 1 and {n}; got {k}.")

    if k * min_w > 1.0 + 1e-12 or k * max_w < 1.0 - 1e-12:
        raise ValidationError(f"Infeasible weight bounds [{min_w}, {max_w}] for cardinality={k}.")

    if k == n:
        support = np.arange(n, dtype=np.int64)
    elif k == 1 and method in ("auto", "exact"):
        # With one selected asset the simplex fixes its weight to one. There
        # is no binary/continuous search to approximate: scan the exact objective.
        objective = (0.5 * ra) * np.diag(cov_mat) - mu
        support = np.array([np.argmin(objective)], dtype=np.int64)
    else:
        q_mat = (0.5 * ra / float(k * k)) * cov_mat
        q_mat = 0.5 * (q_mat + q_mat.T)
        b_vec = -mu / float(k)
        problem = CardinalityProblem(q_mat, b_vec, k)
        ws = None
        if method == "auto":
            bits, _ = _auto_cardinality_selection(
                problem,
                exact_budget,
                rqaoa_options=rqaoa_options,
                rqaoa_solve_options=rqaoa_solve_options,
            )
        elif method == "exact":
            bits = problem.exact(max_states=exact_budget).selection
        elif method == "warm_start_cvar":
            plan = WarmStartCVaRQAOAPlan(
                problem,
                **{
                    "depth": 2,
                    "cvar_alpha": 0.2,
                    "mixer": "warm_start",
                    **dict(warm_start_options or {}),
                },
            )
            res = plan.solve(**{"max_evals": 25, **dict(warm_start_solve_options or {})})
            bits = np.asarray(res.best_bitstring, dtype=np.int64)
            ws = plan.warm_start
        else:
            res = RecursiveQAOAPlan(problem, **dict(rqaoa_options or {})).solve(
                **dict(rqaoa_solve_options or {})
            )
            bits = np.asarray(res.bitstring, dtype=np.int64)
        support = np.flatnonzero(bits == 1)
        if support.shape[0] != k:
            if ws is None:
                ws = warm_start_relaxation(problem)
            support = np.sort(np.argsort(-ws.relaxed_weights)[:k])

    # Solve continuous mean-variance weights on selected support in [min_w, max_w], sum = 1
    if k == 1:
        w_sub = np.array([1.0], dtype=np.float64)
    else:
        cov_sub = cov_mat[np.ix_(support, support)]
        mu_sub = mu[support]
        if k > 32:
            from scipy.linalg import eigvalsh

            max_eig = max(
                float(eigvalsh(cov_sub, subset_by_index=[k - 1, k - 1], check_finite=False)[0]),
                1e-12,
            )
        else:
            max_eig = max(float(np.max(np.linalg.eigvalsh(cov_sub))), 1e-12)
        lip = max(ra * max_eig, 1e-8)
        step = 1.0 / lip
        span = max_w - min_w
        rem_total = 1.0 - k * min_w
        if span <= 1e-15:
            w_sub = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            w_sub = np.full(k, 1.0 / k, dtype=np.float64)
            y = w_sub.copy()
            t_f = 1.0
            for _ in range(max_weight_iterations):
                grad = ra * (cov_sub @ y) - mu_sub
                cand = y - step * grad
                u = _project_capped_simplex((cand - min_w) / span, rem_total / span)
                w_next = min_w + span * u
                if float(np.linalg.norm(w_next - w_sub)) < weight_tolerance:
                    w_sub = w_next
                    break
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
                y = w_next + ((t_f - 1.0) / t_next) * (w_next - w_sub)
                w_sub = w_next
                t_f = t_next

    w = np.zeros(n, dtype=np.float64)
    w[support] = w_sub
    exp_ret = float(np.dot(mu, w))
    vol = math.sqrt(max(float(w @ cov_mat @ w), 0.0))
    if r_mat is not None:
        losses = -(r_mat @ w)
        var_95 = float(np.quantile(losses, 0.95))
        cvar_95 = float(var_95 + np.mean(np.maximum(losses - var_95, 0.0)) / 0.05)
    else:
        cvar_95 = -exp_ret + vol * 2.0627128075074274
    sharpe = (exp_ret / vol) * math.sqrt(periods_per_year) if vol > 1e-12 else 0.0
    eff_n = 1.0 / max(float(np.dot(w, w)), 1e-12)

    return CardinalityPortfolioResult(
        weights=w,
        selected_assets=tuple(int(i) for i in support),
        expected_return=exp_ret,
        volatility=vol,
        sharpe=sharpe,
        cvar_95=cvar_95,
        effective_n=eff_n,
        cardinality=k,
    )


__all__ = [
    "CardinalityPortfolioResult",
    "RQAOAResult",
    "RecursiveQAOAPlan",
    "WSCAOQAResult",
    "WarmStartCVaRQAOAPlan",
    "WarmStartState",
    "optimize_cardinality_portfolio",
    "warm_start_relaxation",
]


@dataclass(frozen=True)
class BlackLittermanResult:
    """
    Analytical Black-Litterman Bayesian posterior paired with cardinality-constrained allocation.
    """

    implied_equilibrium_returns: np.ndarray
    posterior_returns: np.ndarray
    posterior_covariance: np.ndarray
    allocation: CardinalityPortfolioResult
    views_tilt_l2: float


class QuantumBlackLittermanAllocator:
    """Institutional Black-Litterman Bayesian posterior + Warm-Start CVaR-QAOA / RQAOA allocator.

    Computes the exact Black-Litterman posterior:
        Pi = delta * Sigma * w_mkt
        mu_BL = [(tau Sigma)^{-1} + P^T Omega^{-1} P]^{-1} [(tau Sigma)^{-1} Pi + P^T Omega^{-1} Q]
        Sigma_BL = Sigma + [(tau Sigma)^{-1} + P^T Omega^{-1} P]^{-1}
    and solves the cardinality-constrained portfolio selection problem via
    ``optimize_cardinality_portfolio`` with exact classical dominance verification.
    """

    def __init__(
        self,
        *,
        risk_aversion: float,
        tau: float,
        cardinality: int,
        max_weight: float,
        method: str = "warm_start_cvar",
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        ra_f = float(risk_aversion)
        if not math.isfinite(ra_f) or ra_f <= 0.0:
            raise ValidationError(
                f"risk_aversion must be finite and strictly positive; got {risk_aversion}."
            )
        tau_f = float(tau)
        if not math.isfinite(tau_f) or tau_f <= 0.0:
            raise ValidationError(f"tau must be finite and strictly positive; got {tau}.")
        if (
            isinstance(cardinality, (bool, np.bool_))
            or not isinstance(cardinality, (int, np.integer))
            or int(cardinality) < 1
        ):
            raise ValidationError(f"cardinality must be an integer >= 1; got {cardinality}.")
        mw_f = float(max_weight)
        if not math.isfinite(mw_f) or mw_f <= 0.0 or mw_f > 1.0:
            raise ValidationError(f"max_weight must be in (0, 1]; got {max_weight}.")
        self.risk_aversion = ra_f
        self.tau = tau_f
        self.cardinality = int(cardinality)
        if not isinstance(method, str) or method not in ("auto", "warm_start_cvar", "rqaoa"):
            raise ValidationError(
                f"method must be 'auto', 'warm_start_cvar', or 'rqaoa'; got {method!r}."
            )
        self.max_weight = mw_f
        self.method = method
        self.seed = int(seed)

    def allocate(
        self,
        covariance: np.ndarray,
        market_weights: np.ndarray,
        *,
        pick_matrix: np.ndarray | None = None,
        view_returns: np.ndarray | None = None,
        view_uncertainty: np.ndarray | None = None,
    ) -> BlackLittermanResult:
        cov = np.asarray(covariance, dtype=np.float64)
        w_mkt = np.asarray(market_weights, dtype=np.float64).reshape(-1)
        n = w_mkt.shape[0]
        if cov.shape != (n, n) or n < 2:
            raise ValidationError("covariance must be (N, N) matching market_weights (N >= 2).")
        if not np.all(np.isfinite(cov)):
            raise ValidationError("covariance must contain only finite values.")
        if not np.all(np.isfinite(w_mkt)):
            raise ValidationError("market_weights must contain only finite values.")
        w_sum = float(np.sum(w_mkt))
        if np.any(w_mkt < 0.0) or w_sum <= 1e-12:
            raise ValidationError(
                "market_weights must be non-negative with a strictly positive sum."
            )
        if (pick_matrix is None) != (view_returns is None):
            raise ValidationError(
                "pick_matrix and view_returns must both be provided or both be None."
            )
        if view_uncertainty is not None and pick_matrix is None:
            raise ValidationError("view_uncertainty requires both pick_matrix and view_returns.")
        cov = 0.5 * (cov + cov.T) + 1e-10 * np.eye(n)
        w_mkt = w_mkt / w_sum
        pi = self.risk_aversion * (cov @ w_mkt)

        if pick_matrix is None and view_returns is None:
            mu_bl = pi.copy()
            cov_bl = cov * (1.0 + self.tau)
        else:
            P = np.asarray(pick_matrix, dtype=np.float64)
            Q = np.asarray(view_returns, dtype=np.float64).reshape(-1)
            if P.ndim == 1:
                P = P[None, :]
            k = P.shape[0]
            if P.shape[1] != n or Q.shape[0] != k:
                raise ValidationError(
                    "pick_matrix (K, N) and view_returns (K,) dimensions must match."
                )
            if not np.all(np.isfinite(P)) or not np.all(np.isfinite(Q)):
                raise ValidationError(
                    "pick_matrix and view_returns must contain only finite values."
                )
            tau_cov = self.tau * cov
            if view_uncertainty is None:
                # He-Litterman proportional uncertainty Omega = diag(P (tau Sigma) P^T)
                omega = np.diag(np.maximum(np.diag(P @ tau_cov @ P.T), 1e-8))
            else:
                omega = np.asarray(view_uncertainty, dtype=np.float64)
                if not np.all(np.isfinite(omega)):
                    raise ValidationError("view_uncertainty must contain only finite values.")
                if omega.ndim == 1:
                    if omega.shape != (k,) or np.any(omega <= 0.0):
                        raise ValidationError(
                            "1D view_uncertainty must have length K with strictly positive entries."
                        )
                    omega = np.diag(omega)
                elif omega.ndim == 2:
                    if omega.shape != (k, k):
                        raise ValidationError(
                            f"2D view_uncertainty must have shape ({k}, {k}); got {omega.shape}."
                        )
                    if not np.allclose(omega, omega.T, rtol=1e-5, atol=1e-8):
                        raise ValidationError("view_uncertainty must be symmetric.")
                    omega = 0.5 * (omega + omega.T)
                    try:
                        from scipy.linalg import cho_factor

                        cho_factor(omega, lower=True, check_finite=False)
                    except np.linalg.LinAlgError as exc:
                        raise ValidationError(
                            "view_uncertainty must be symmetric positive definite."
                        ) from exc
                else:
                    raise ValidationError("view_uncertainty must be a 1D or 2D array.")
            try:
                # Woodbury closed-form:
                # M = Omega + P (tau Sigma) P^T  (K x K, SPD)
                # S = (tau Sigma) P^T            (N x K)
                # post_cov_mean = tau Sigma - S M^{-1} S^T
                # mu_BL = Pi + S M^{-1} (Q - P Pi)
                S = tau_cov @ P.T
                M = omega + P @ S
                M = 0.5 * (M + M.T)
                rhs_k = np.empty((k, n + 1), dtype=np.float64)
                rhs_k[:, :n] = S.T
                rhs_k[:, n] = Q - P @ pi
                try:
                    from scipy.linalg import cho_factor, cho_solve

                    cf = cho_factor(M, lower=True, check_finite=False)
                    sol_k = cho_solve(cf, rhs_k, check_finite=False)
                except np.linalg.LinAlgError:
                    sol_k = np.linalg.solve(M, rhs_k)
                post_cov_mean = tau_cov - S @ sol_k[:, :n]
                mu_bl = pi + S @ sol_k[:, n]
            except np.linalg.LinAlgError as exc:
                raise ValidationError(
                    "Singular covariance or view_uncertainty in Black-Litterman posterior."
                ) from exc
            cov_bl = 0.5 * ((cov + post_cov_mean) + (cov + post_cov_mean).T)

        alloc = optimize_cardinality_portfolio(
            expected_returns=mu_bl,
            cov=cov_bl,
            cardinality=min(self.cardinality, n),
            risk_aversion=self.risk_aversion,
            max_weight=self.max_weight,
            method=self.method,
            seed=self.seed,
        )
        return BlackLittermanResult(
            implied_equilibrium_returns=pi,
            posterior_returns=mu_bl,
            posterior_covariance=cov_bl,
            allocation=alloc,
            views_tilt_l2=float(np.linalg.norm(mu_bl - pi)),
        )


@dataclass(frozen=True)
class OptimalExecutionResult:
    """Result of Almgren-Chriss quantum-discrete vs continuous optimal order execution."""

    trade_schedule: np.ndarray
    inventory_trajectory: np.ndarray
    continuous_schedule: np.ndarray
    continuous_inventory: np.ndarray
    expected_cost: float
    permanent_impact_cost: float
    temporary_impact_cost: float
    spread_cost: float
    execution_variance: float
    certainty_equivalent_cost: float
    continuous_benchmark_ce: float
    lot_quantization_gap: float
    num_qubits_qubo: int


class QuantumOptimalExecutionPlanner:
    """Almgren-Chriss multi-period optimal liquidation with discrete lot & participation
    constraints.

    Solves the institutional optimal execution objective
    ``min_{n_1,...,n_T} E[C(n)] + lambda * Var[C(n)]`` subject to ``sum_k n_k = X``,
    ``0 <= n_k <= max_slice_shares``, and discrete lot quantization ``n_k in lot_size * Z_+``.
    The total must be an integer multiple of the requested lot size:
    - Computes the exact closed-form discrete-time Almgren-Chriss hyperbolic-sinh trajectory
      (Almgren & Chriss, J. Risk 2001) as the unconstrained continuous lower bound.
    - Reports the binary QUBO encoding width and uses a continuous warm start with
      constrained integer exchange refinement to guarantee full liquidation in whole lots.
    """

    def __init__(
        self,
        *,
        total_shares: float,
        num_slices: int,
        horizon: float,
        volatility: float,
        permanent_impact: float,
        temporary_impact: float,
        bid_ask_spread: float,
        risk_aversion: float,
        lot_size: float,
        max_slice_fraction: float,
    ) -> None:
        num_slices = integer(num_slices, "num_slices", 1)
        (
            total_shares,
            horizon,
            volatility,
            permanent_impact,
            temporary_impact,
            bid_ask_spread,
            risk_aversion,
            lot_size,
            max_slice_fraction,
        ) = map(
            real,
            (
                total_shares,
                horizon,
                volatility,
                permanent_impact,
                temporary_impact,
                bid_ask_spread,
                risk_aversion,
                lot_size,
                max_slice_fraction,
            ),
        )
        if total_shares <= 0.0 or horizon <= 0.0:
            raise ValidationError("total_shares and horizon must be positive.")
        if (
            volatility < 0.0
            or permanent_impact < 0.0
            or temporary_impact <= 0.0
            or bid_ask_spread < 0.0
        ):
            raise ValidationError(
                "Impact/volatility parameters must be non-negative (temporary_impact > 0)."
            )
        if risk_aversion < 0.0 or lot_size <= 0.0 or not (0.0 < max_slice_fraction <= 1.0):
            raise ValidationError(
                "risk_aversion >= 0, lot_size > 0, and 0 < max_slice_fraction <= 1 required."
            )
        if int(num_slices) * float(max_slice_fraction) < 1.0 - 1e-12:
            raise ValidationError(
                "Infeasible execution schedule: num_slices * max_slice_fraction must be >= 1.0."
            )
        tau_val = float(horizon) / float(int(num_slices))
        if float(temporary_impact) <= 0.5 * float(permanent_impact) * tau_val:
            raise ValidationError(
                "Almgren-Chriss convexity requires temporary_impact > 0.5 * permanent_impact * "
                "(horizon / num_slices)."
            )
        self.total_shares = float(total_shares)
        self.num_slices = int(num_slices)
        self.horizon = float(horizon)
        self.tau = self.horizon / self.num_slices
        self.volatility = float(volatility)
        self.gamma = float(permanent_impact)
        self.eta = float(temporary_impact)
        self.epsilon = 0.5 * float(bid_ask_spread)
        self.risk_aversion = float(risk_aversion)
        self.lot_size = float(lot_size)
        self.max_slice_fraction = float(max_slice_fraction)

    def _evaluate_schedule(
        self, trades: np.ndarray
    ) -> tuple[float, float, float, float, float, float]:
        """Exact Almgren-Chriss implementation shortfall decomposition."""
        n = np.asarray(trades, dtype=np.float64)
        inv = np.empty(self.num_slices + 1, dtype=np.float64)
        inv[0] = self.total_shares
        inv[1:] = self.total_shares - np.cumsum(n)
        # Eq. (6):
        # E[C] = 0.5 * gamma * X^2 + epsilon * sum |n_k| + ((eta / tau) - 0.5 * gamma) * sum(n_k^2)
        perm_cost = 0.5 * self.gamma * (self.total_shares**2) - 0.5 * self.gamma * float(
            np.sum(n * n)
        )
        temp_cost = (self.eta / self.tau) * float(np.sum(n * n))
        spread_cost = self.epsilon * float(np.sum(np.abs(n)))
        exp_cost = perm_cost + temp_cost + spread_cost
        # Variance: sigma^2 * tau * sum_{k=1}^{T-1} x_k^2
        exec_var = (self.volatility**2) * self.tau * float(np.sum(inv[1:-1] ** 2))
        ce_cost = exp_cost + self.risk_aversion * exec_var
        return exp_cost, perm_cost, temp_cost, spread_cost, exec_var, ce_cost

    def _continuous_almgren_chriss(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact closed-form discrete-time Almgren-Chriss hyperbolic-sinh trajectory."""
        T = self.num_slices
        eta_tilde = self.eta - 0.5 * self.gamma * self.tau
        kappa_tilde_sq = (self.risk_aversion * (self.volatility**2)) / eta_tilde
        # 2*asinh avoids cancellation in acosh(1 + x) near zero.
        kappa_tau = 2.0 * math.asinh(0.5 * self.tau * math.sqrt(kappa_tilde_sq))
        if kappa_tau == 0.0:
            # TWAP limit (risk-neutral)
            inv = np.linspace(self.total_shares, 0.0, T + 1, dtype=np.float64)
        else:
            ks = np.arange(T + 1, dtype=np.float64)
            denom = -math.expm1(-2.0 * kappa_tau * T)
            inv = (
                self.total_shares
                * np.exp(-kappa_tau * ks)
                * (-np.expm1(-2.0 * kappa_tau * (T - ks)))
                / denom
            )
            inv[0] = self.total_shares
            inv[-1] = 0.0
        trades = inv[:-1] - inv[1:]
        return trades, inv

    def solve(self) -> OptimalExecutionResult:
        """Compute continuous Almgren-Chriss benchmark and discrete QUBO-optimized lot schedule."""
        cont_trades, cont_inv = self._continuous_almgren_chriss()
        _, _, _, _, _, cont_ce = self._evaluate_schedule(cont_trades)

        ratio = self.total_shares / self.lot_size
        if not math.isfinite(ratio) or ratio >= 2 ** (np.finfo(np.float64).nmant + 1):
            raise ResourceError("Number of lots exceeds exact float64 integer resolution.")
        total_lots = round(ratio)
        if total_lots < 1 or not math.isclose(
            ratio, total_lots, rel_tol=0.0, abs_tol=4 * math.ulp(ratio)
        ):
            raise ValidationError("total_shares must be an integer multiple of lot_size.")
        eff_lot = self.lot_size
        capacity = self.max_slice_fraction * total_lots
        max_lots_per_slice = math.floor(
            capacity if capacity.is_integer() else math.nextafter(capacity, math.inf)
        )

        if self.num_slices * max_lots_per_slice < total_lots:
            raise ValidationError(
                f"Infeasible discrete lot schedule: num_slices ({self.num_slices}) * "
                f"max_lots_per_slice ({max_lots_per_slice}) < total_lots ({total_lots}) "
                f"for max_slice_fraction={self.max_slice_fraction}."
            )
        bits_per_slice = max_lots_per_slice.bit_length()
        num_qubits_qubo = self.num_slices * bits_per_slice

        # Warm-start from continuous Almgren-Chriss projection onto feasible lot simplex
        raw_lots = np.clip(cont_trades / eff_lot, 0.0, float(max_lots_per_slice))
        lots = np.floor(raw_lots).astype(np.int64)
        rem = total_lots - int(np.sum(lots))
        frac = raw_lots - lots
        order = np.argsort(-frac)
        for idx in order:
            if rem <= 0:
                break
            if lots[idx] < max_lots_per_slice:
                lots[idx] += 1
                rem -= 1
        # Bulk water filling: same capped round-robin allocation without one
        # iteration per lot, including very large integer positions.
        while rem > 0:
            vacant = np.flatnonzero(lots < max_lots_per_slice)
            if vacant.size == 0:
                raise ValidationError("No feasible discrete lot allocation.")
            rounds = rem // vacant.size
            if not rounds:
                lots[vacant[:rem]] += 1
                rem = 0
            else:
                increments = np.minimum(max_lots_per_slice - lots[vacant], rounds)
                lots[vacant] += increments
                rem -= int(increments.sum())
        if rem < 0:
            raise ValidationError("Numerically inconsistent discrete lot allocation.")

        # Improve the discrete objective one pairwise lot exchange at a time using O(1)
        # incremental delta updates on the quadratic impact + inventory variance objective.
        T = self.num_slices
        c2 = (self.eta / self.tau) - 0.5 * self.gamma
        cv = self.risk_aversion * (self.volatility**2) * self.tau
        d = eff_lot
        d2 = d * d
        trades = lots.astype(np.float64) * d
        # inv_mid[k] = x_k for k = 1..T-1 (length T, with inv_mid[0] = 0 for prefix sum indexing)
        inv_mid = np.empty(T, dtype=np.float64)
        inv_mid[0] = 0.0
        inv_mid[1:] = self.total_shares - np.cumsum(trades[:-1])
        # pref[k] = sum_{r=1}^{k} x_r for k = 0..T-1
        pref = np.cumsum(inv_mid)
        j_idx = np.arange(T, dtype=np.float64)

        # Stop at a pairwise local minimum, not a fixed number of sweeps.
        # Compare the variable part of the objective (large constant costs
        # do not determine whether an exchange improves the allocation).
        score = c2 * float(trades @ trades) + cv * float(inv_mid @ inv_mid)
        if not math.isfinite(score):
            raise ValidationError("Discrete execution objective exceeds floating-point range.")
        improved = True
        while improved:
            improved = False
            for i in range(T):
                if lots[i] <= 0:
                    continue
                j_start = 0
                while lots[i] > 0 and j_start < T:
                    # Vectorized O(T) evaluation of delta_ce for all j >= j_start
                    t_i = float(trades[i])
                    p_i = float(pref[i])
                    # delta(sum n^2) = 2*d*(n_j - n_i + d)
                    d_n2 = 2.0 * d * (trades[j_start:] - t_i + d)
                    # delta(sum x^2):
                    #   j > i: +2*d*(pref[j] - pref[i]) + (j - i)*d^2
                    #   j < i: -2*d*(pref[i] - pref[j]) + (i - j)*d^2
                    # Both equal 2*d*(pref[j] - pref[i]) + |j - i|*d^2!
                    d_x2 = (
                        2.0 * d * (pref[j_start:] - p_i) + np.abs(j_idx[j_start:] - float(i)) * d2
                    )
                    delta_ce = c2 * d_n2 + cv * d_x2
                    valid = lots[j_start:] < max_lots_per_slice
                    if j_start <= i:
                        valid[i - j_start] = False
                    cand_js = np.flatnonzero(valid & (delta_ce < 0.0))
                    if cand_js.size == 0:
                        break
                    j = j_start + int(cand_js[0])
                    j_start = j + 1
                    # The exchange objective is quadratic in the number of lots.
                    # Minimize it on the actual feasible integer interval.
                    quadratic = (2 * c2 + cv * abs(j - i)) * d2
                    linear = float(delta_ce[int(cand_js[0])]) - quadratic
                    limit = min(int(lots[i]), max_lots_per_slice - int(lots[j]))
                    count = (
                        max(1, round(min(limit, -linear / (2 * quadratic))))
                        if quadratic > 0.0
                        else 1
                    )
                    candidate = lots.copy()
                    candidate[i] -= count
                    candidate[j] += count
                    new_trades = candidate.astype(np.float64) * d
                    new_inv = np.empty_like(inv_mid)
                    new_inv[0] = 0.0
                    new_inv[1:] = self.total_shares - np.cumsum(new_trades[:-1])
                    new_score = c2 * float(new_trades @ new_trades) + cv * float(new_inv @ new_inv)
                    if new_score >= score:
                        continue
                    lots, trades, inv_mid, score = candidate, new_trades, new_inv, new_score
                    pref = np.cumsum(inv_mid)
                    improved = True

        best_trades = lots.astype(np.float64) * eff_lot
        best_metrics = self._evaluate_schedule(best_trades)

        inv_disc = np.empty(self.num_slices + 1, dtype=np.float64)
        inv_disc[0] = self.total_shares
        inv_disc[1:] = self.total_shares - np.cumsum(best_trades)
        inv_disc[-1] = 0.0
        exp_c, perm_c, temp_c, spr_c, var_c, ce_c = best_metrics
        return OptimalExecutionResult(
            trade_schedule=best_trades,
            inventory_trajectory=inv_disc,
            continuous_schedule=cont_trades,
            continuous_inventory=cont_inv,
            expected_cost=exp_c,
            permanent_impact_cost=perm_c,
            temporary_impact_cost=temp_c,
            spread_cost=spr_c,
            execution_variance=var_c,
            certainty_equivalent_cost=ce_c,
            continuous_benchmark_ce=cont_ce,
            lot_quantization_gap=max(0.0, ce_c - cont_ce),
            num_qubits_qubo=num_qubits_qubo,
        )


def fast_qaoa_ising_expectation(
    cost_diag: np.ndarray,
    gammas: Sequence[float] | np.ndarray,
    betas: Sequence[float] | np.ndarray,
    *,
    init_state: np.ndarray | None = None,
    cvar_alpha: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Evaluate p-layer QAOA Ising expectation (or CVaR-alpha tail energy) via fused C99 kernel.

    Applies ``prod_{l=1}^p exp(-i beta_l sum_j X_j) exp(-i gamma_l C) |psi_0>`` in a single
    GIL-free OpenMP C99 call (``qaoa_ising_layer_batch``) with exact NumPy fallback.
    """
    c_arr = np.ascontiguousarray(cost_diag, dtype=np.float64).reshape(-1)
    dim = c_arr.shape[0]
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValidationError("cost_diag length must be a power of 2 (>= 2).")
    g_arr = np.ascontiguousarray(gammas, dtype=np.float64).reshape(-1)
    b_arr = np.ascontiguousarray(betas, dtype=np.float64).reshape(-1)
    if g_arr.shape[0] != b_arr.shape[0]:
        raise ValidationError("gammas and betas must have identical length.")
    if not (0.0 < float(cvar_alpha) <= 1.0):
        raise ValidationError("cvar_alpha must lie in (0, 1].")

    if init_state is None:
        psi = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
    else:
        psi = np.ascontiguousarray(init_state, dtype=np.complex128).reshape(-1).copy()
        if psi.shape[0] != dim:
            raise ValidationError("init_state length must match cost_diag.")

    try:
        from ..sim import _cpu_kernels as _ck

        c_fn = getattr(_ck, "qaoa_ising_layer_batch", None)
    except ImportError:
        c_fn = None

    if c_fn is not None:
        mean_e = float(c_fn(psi, c_arr, g_arr, b_arr))
    else:
        n_q = dim.bit_length() - 1
        tmp = np.empty(dim >> 1, dtype=np.complex128)
        for g_val, b_val in zip(g_arr, b_arr, strict=False):
            gf = float(g_val)
            bf = float(b_val)
            if gf != 0.0:
                psi *= np.exp(-1j * gf * c_arr)
            if bf != 0.0:
                _apply_rx_layer(psi, n_q, bf, tmp)
        probs = psi.real * psi.real + psi.imag * psi.imag
        mean_e = float(np.dot(probs, c_arr))

    if float(cvar_alpha) == 1.0:
        return mean_e, psi
    probs = psi.real * psi.real + psi.imag * psi.imag
    cvar_e = _weighted_cvar_partition(c_arr, probs, float(cvar_alpha))
    return cvar_e, psi


def fast_qaoa_ising_value_and_grad(
    cost_diag: np.ndarray,
    gammas: Sequence[float] | np.ndarray,
    betas: Sequence[float] | np.ndarray,
    *,
    init_state: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact p-layer QAOA energy and analytical (dE/dgamma, dE/dbeta) via reverse-mode
    adjoint.

    Uses the O(p * 2^n) GIL-free OpenMP C99 kernel ``qaoa_ising_adjoint_grad`` (O(2^n) memory,
    independent of depth p) with an exact NumPy reverse-mode adjoint fallback.
    """
    c_arr = np.ascontiguousarray(cost_diag, dtype=np.float64).reshape(-1)
    dim = c_arr.shape[0]
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValidationError("cost_diag length must be a power of 2 (>= 2).")
    g_arr = np.ascontiguousarray(gammas, dtype=np.float64).reshape(-1)
    b_arr = np.ascontiguousarray(betas, dtype=np.float64).reshape(-1)
    if g_arr.shape[0] != b_arr.shape[0]:
        raise ValidationError("gammas and betas must have identical length.")

    if init_state is None:
        psi0 = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
    else:
        psi0 = np.ascontiguousarray(init_state, dtype=np.complex128).reshape(-1)
        if psi0.shape[0] != dim:
            raise ValidationError("init_state length must match cost_diag.")

    p_layers = g_arr.shape[0]
    grad_g = np.zeros(p_layers, dtype=np.float64)
    grad_b = np.zeros(p_layers, dtype=np.float64)

    try:
        from ..sim import _cpu_kernels as _ck

        c_fn = getattr(_ck, "qaoa_ising_adjoint_grad", None)
    except ImportError:
        c_fn = None

    if c_fn is not None:
        energy = float(c_fn(psi0, c_arr, g_arr, b_arr, grad_g, grad_b))
        return energy, grad_g, grad_b

    # Exact NumPy reverse-mode adjoint fallback (identical O(p * 2^n) math)
    n_q = dim.bit_length() - 1
    psi = psi0.copy()
    tmp_p = np.empty(dim >> 1, dtype=np.complex128)
    for g_val, b_val in zip(g_arr, b_arr, strict=False):
        gf, bf = float(g_val), float(b_val)
        if gf != 0.0:
            psi *= np.exp(-1j * gf * c_arr)
        if bf != 0.0:
            _apply_rx_layer(psi, n_q, bf, tmp_p)

    energy = float(np.dot(psi.real * psi.real + psi.imag * psi.imag, c_arr))
    lam = (c_arr * psi).astype(np.complex128, copy=True)

    for layer in range(p_layers - 1, -1, -1):
        gf, bf = float(g_arr[layer]), float(b_arr[layer])
        cb = math.cos(bf)
        isb = 1j * math.sin(bf)
        gb_sum = 0.0
        for axis in range(n_q):
            left = 1 << axis
            right = 1 << (n_q - 1 - axis)
            p_view = psi.reshape(left, 2, right)
            l_view = lam.reshape(left, 2, right)
            p0 = p_view[:, 0, :].copy()
            p1 = p_view[:, 1, :].copy()
            l0 = l_view[:, 0, :].copy()
            l1 = l_view[:, 1, :].copy()
            gb_sum += float(
                np.sum(
                    l0.real * p1.imag - l0.imag * p1.real + l1.real * p0.imag - l1.imag * p0.real
                )
            )
            if bf != 0.0:
                p_view[:, 0, :] = cb * p0 + isb * p1
                p_view[:, 1, :] = cb * p1 + isb * p0
                l_view[:, 0, :] = cb * l0 + isb * l1
                l_view[:, 1, :] = cb * l1 + isb * l0
        grad_b[layer] = 2.0 * gb_sum

        grad_g[layer] = 2.0 * float(np.dot(c_arr, lam.real * psi.imag - lam.imag * psi.real))
        if gf != 0.0 and layer > 0:
            ph = np.exp(1j * gf * c_arr)
            psi *= ph
            lam *= ph

    return energy, grad_g, grad_b


def optimize_qaoa_ising_lbfgs(
    cost_diag: np.ndarray,
    p_layers: int,
    *,
    init_gammas: Sequence[float] | np.ndarray | None = None,
    init_betas: Sequence[float] | np.ndarray | None = None,
    init_state: np.ndarray | None = None,
    maxiter: int,
) -> dict[str, Any]:
    """
    Minimize p-layer QAOA Ising energy using L-BFGS-B with exact C99 reverse-mode adjoint gradients.
    """
    from scipy.optimize import minimize

    c_arr = np.ascontiguousarray(cost_diag, dtype=np.float64).reshape(-1)
    dim = c_arr.shape[0]
    if p_layers < 1:
        raise ValidationError("p_layers must be >= 1.")
    if init_gammas is None:
        g0 = np.linspace(0.15, 0.75, p_layers, dtype=np.float64)
    else:
        g0 = np.asarray(init_gammas, dtype=np.float64).reshape(p_layers)
    if init_betas is None:
        b0 = np.linspace(0.65, 0.15, p_layers, dtype=np.float64)
    else:
        b0 = np.asarray(init_betas, dtype=np.float64).reshape(p_layers)
    if init_state is None:
        psi0 = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
    else:
        psi0 = np.ascontiguousarray(init_state, dtype=np.complex128).reshape(-1)

    x0 = np.concatenate([g0, b0])
    init_energy, _, _ = fast_qaoa_ising_value_and_grad(c_arr, g0, b0, init_state=psi0)

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        e, gg, gb = fast_qaoa_ising_value_and_grad(
            c_arr, x[:p_layers], x[p_layers:], init_state=psi0
        )
        return e, np.concatenate([gg, gb])

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": int(maxiter)})
    opt_g = res.x[:p_layers].copy()
    opt_b = res.x[p_layers:].copy()
    final_energy, final_state = fast_qaoa_ising_expectation(c_arr, opt_g, opt_b, init_state=psi0)
    probs = final_state.real * final_state.real + final_state.imag * final_state.imag
    best_idx = int(np.argmax(probs))
    return {
        "initial_energy": float(init_energy),
        "final_energy": float(final_energy),
        "exact_ground_energy": float(np.min(c_arr)),
        "gammas": opt_g,
        "betas": opt_b,
        "best_bitstring_index": best_idx,
        "best_bitstring_cost": float(c_arr[best_idx]),
        "ground_overlap_prob": float(probs[int(np.argmin(c_arr))]),
        "nfev": int(res.nfev),
        "success": bool(res.success),
    }


class QuantumBifurcationQUBOSolver:
    """Quantum-inspired Discrete Simulated Bifurcation (dSB, Goto et al. Science Advances 2021)
    QUBO/Ising solver.

    Solves arbitrary-N-variable QUBO ``min_{z in {0,1}^N} z^T Q z + q^T z`` (or Ising
    ``min_{s in {-1,+1}^N} -0.5 s^T J s - h^T s``) via parallel symplectic Kerr-nonlinear
    oscillator trajectories with automatic C99 OpenMP / BLAS-GEMM dispatch.
    """

    def __init__(
        self,
        *,
        n_trajectories: int,
        n_steps: int,
        dt: float,
        a0: float,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        self.n_trajectories = int(n_trajectories)
        self.n_steps = int(n_steps)
        self.dt = float(dt)
        self.a0 = float(a0)
        self.seed = int(seed)

    def solve_ising(
        self,
        J: np.ndarray,
        h: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Minimize Ising energy ``E(s) = -0.5 s^T J s - h^T s`` across arbitrary N spins."""
        j_mat = np.asarray(J, dtype=np.float64)
        if j_mat.ndim != 2 or j_mat.shape[0] != j_mat.shape[1] or j_mat.shape[0] < 2:
            raise ValidationError("J must be a square matrix of size >= 2.")
        if not np.all(np.isfinite(j_mat)):
            raise ValidationError("J must contain only finite real values.")
        n = int(j_mat.shape[0])
        j_sym = 0.5 * (j_mat + j_mat.T)
        np.fill_diagonal(j_sym, 0.0)
        j_sym = np.ascontiguousarray(j_sym, dtype=np.float64)
        if h is None:
            h_vec = np.zeros(n, dtype=np.float64)
        else:
            h_arr = np.asarray(h, dtype=np.float64)
            if h_arr.size != n:
                raise ValidationError(f"h must have length {n}; got shape {h_arr.shape}.")
            if not np.all(np.isfinite(h_arr)):
                raise ValidationError("h must contain only finite real values.")
            h_vec = np.ascontiguousarray(h_arr.reshape(n))

        j_std = float(np.std(j_sym))
        c0 = 0.5 / (math.sqrt(float(n)) * max(j_std, 1e-6))
        rng = np.random.default_rng(self.seed)
        x = np.ascontiguousarray(
            0.02 * rng.standard_normal((self.n_trajectories, n)), dtype=np.float64
        )
        y = np.ascontiguousarray(
            0.02 * rng.standard_normal((self.n_trajectories, n)), dtype=np.float64
        )

        try:
            from ..sim import _cpu_kernels as _ck

            c_fn = getattr(_ck, "simulated_bifurcation_ising_batch", None)
        except ImportError:
            c_fn = None

        if c_fn is not None and (n <= 128 or self.n_trajectories <= 4):
            spins = np.empty((self.n_trajectories, n), dtype=np.int8)
            energies = np.empty(self.n_trajectories, dtype=np.float64)
            c_fn(j_sym, h_vec, x, y, self.dt, self.a0, c0, self.n_steps, spins, energies)
        else:
            dt_a0 = self.dt * self.a0
            dt_c0 = self.dt * c0
            inv_steps = self.a0 / float(self.n_steps)
            for step in range(self.n_steps):
                ak = step * inv_steps
                sgn = np.where(x >= 0.0, 1.0, -1.0)
                field = sgn @ j_sym + h_vec
                y += (-self.dt * (self.a0 - ak)) * x + dt_c0 * field
                x += dt_a0 * y
                hit = np.abs(x) > 1.0
                np.clip(x, -1.0, 1.0, out=x)
                y = np.where(hit, 0.0, y)
            spins = np.where(x >= 0.0, 1, -1).astype(np.int8)
            spf = spins.astype(np.float64)
            energies = -0.5 * np.sum((spf @ j_sym) * spf, axis=1) - spf @ h_vec

        best_idx = int(np.argmin(energies))
        return {
            "best_spins": spins[best_idx].copy(),
            "best_energy": float(energies[best_idx]),
            "mean_energy": float(np.mean(energies)),
            "all_energies": energies,
            "num_spins": n,
        }

    def solve_qubo(
        self,
        Q: np.ndarray,
        linear: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Minimize QUBO ``z^T Q z + linear^T z`` for ``z in {0, 1}^N`` via exact Ising mapping."""
        q_mat = np.asarray(Q, dtype=np.float64)
        if q_mat.ndim != 2 or q_mat.shape[0] != q_mat.shape[1] or q_mat.shape[0] < 2:
            raise ValidationError("Q must be a square matrix of size >= 2.")
        if not np.all(np.isfinite(q_mat)):
            raise ValidationError("Q must contain only finite real values.")
        n = int(q_mat.shape[0])
        q_sym = 0.5 * (q_mat + q_mat.T)
        if linear is None:
            lin = np.zeros(n, dtype=np.float64)
        else:
            lin_arr = np.asarray(linear, dtype=np.float64)
            if lin_arr.size != n:
                raise ValidationError(f"linear must have length {n}; got shape {lin_arr.shape}.")
            if not np.all(np.isfinite(lin_arr)):
                raise ValidationError("linear must contain only finite real values.")
            lin = lin_arr.reshape(n)
        # z = (1 + s)/2 -> z^T Q z + lin^T z = 0.25 s^T Q_off s + (0.5 Q 1 + 0.5 lin)^T s + const
        j_ising = -0.5 * q_sym.copy()
        np.fill_diagonal(j_ising, 0.0)
        h_ising = -0.5 * (q_sym.sum(axis=1) + lin)
        res = self.solve_ising(j_ising, h_ising)
        z_best = ((res["best_spins"] + 1) // 2).astype(np.int8)
        zf = z_best.astype(np.float64)
        qubo_val = float(zf @ q_sym @ zf + lin @ zf)
        return {
            "best_bitstring": z_best,
            "best_qubo_value": qubo_val,
            "best_ising_energy": res["best_energy"],
            "num_variables": n,
        }


def fast_ising_cost_diagonal(
    J: np.ndarray,
    h: np.ndarray | None = None,
    *,
    offset: float = 0.0,
) -> np.ndarray:
    """Compute exact 2^n Ising cost diagonal C(z) = offset + sum_i h_i s_i + sum_{i<j} J_{ij} s_i
    s_j.

    Uses the chunked OpenMP Gray-code incremental C99 kernel ``ising_cost_diag_batch``
    with a NumPy fallback. Both paths return the same diagonal in basis-index order.
    """
    j_mat = np.asarray(J, dtype=np.float64)
    if j_mat.ndim != 2 or j_mat.shape[0] != j_mat.shape[1] or j_mat.shape[0] < 1:
        raise ValidationError("J must be a square 2D array.")
    n = int(j_mat.shape[0])
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    j_sym = np.ascontiguousarray(j_sym, dtype=np.float64)
    h_vec = (
        np.zeros(n, dtype=np.float64)
        if h is None
        else np.ascontiguousarray(np.asarray(h, dtype=np.float64).reshape(n))
    )
    out = np.empty(1 << n, dtype=np.float64)

    try:
        from ..sim import _cpu_kernels as _ck

        c_fn = getattr(_ck, "ising_cost_diag_batch", None)
    except ImportError:
        c_fn = None

    if c_fn is not None and n <= 26:
        c_fn(j_sym, h_vec, float(offset), out)
        return out

    return _ising_cost_diagonal_vec(h_vec, j_sym, float(offset), lsb=True)


class HierarchicalRiskParityAllocator:
    """Hierarchical Risk Parity (López de Prado 2016) & Exact Convex Equal Risk Contribution (ERC)
    Allocator.

    Avoids ill-conditioned covariance matrix inversion via correlation-distance hierarchical
    clustering, quasi-diagonal seriation, and recursive inverse-variance bisection
    (``allocate_hrp``),
    paired with exact convex Spinu (2013) Newton-log-barrier Equal Risk Contribution
    (``allocate_erc``)
    and full Euler risk-contribution / diversification-ratio auditing.
    """

    @staticmethod
    def _validate_covariance(cov: np.ndarray) -> np.ndarray:
        c = np.asarray(cov, dtype=np.float64)
        if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 1:
            raise ValidationError("cov must be a non-empty 2D square matrix.")
        if not np.all(np.isfinite(c)):
            raise ValidationError("cov must contain only finite values.")
        if not np.allclose(c, c.T, rtol=1e-6, atol=1e-8):
            raise ValidationError("cov must be symmetric.")
        c = 0.5 * (c + c.T)
        if np.any(np.diag(c) < 0.0):
            raise ValidationError("cov diagonal variances must be non-negative.")
        # Fast Cholesky SPD check (O(N^3/3)); fall back to eigvalsh only for boundary/PSD matrices
        try:
            from scipy.linalg import cho_factor

            cho_factor(c, lower=True, check_finite=False)
            return c
        except np.linalg.LinAlgError:
            pass
        min_eig = float(np.min(np.linalg.eigvalsh(c)))
        if min_eig < -1e-10:
            raise ValidationError(
                f"cov must be positive semidefinite (min eigenvalue {min_eig:.3e} < -1e-10)."
            )
        return c

    @staticmethod
    def _audit_portfolio(cov: np.ndarray, weights: np.ndarray, method: str) -> dict[str, Any]:
        w = np.asarray(weights, dtype=np.float64)
        diag = np.diag(cov)
        diag_scale = float(np.max(diag)) if diag.size > 0 else 0.0
        port_var = float(w @ cov @ w)
        var_tol = 1e-15 * max(diag_scale, 1.0)
        if port_var <= var_tol:
            port_vol = 0.0
            rc = np.zeros_like(w)
            n = w.shape[0]
            rc_frac = np.full(n, 1.0 / n, dtype=np.float64) if n > 0 else np.zeros_like(w)
            div_ratio = 1.0
        else:
            port_vol = math.sqrt(port_var)
            mrc = (cov @ w) / port_vol
            rc = w * mrc
            rc_frac = rc / port_vol
            asset_vols = np.sqrt(np.maximum(diag, 0.0))
            div_ratio = float(np.dot(w, asset_vols) / port_vol)
        eff_n = float(1.0 / max(float(np.sum(w * w)), 1e-18))
        return {
            "weights": w,
            "portfolio_vol": port_vol,
            "risk_contributions": rc,
            "risk_contribution_fractions": rc_frac,
            "max_rc_dispersion": float(np.max(rc_frac) - np.min(rc_frac))
            if rc_frac.size > 0
            else 0.0,
            "diversification_ratio": div_ratio,
            "effective_n": eff_n,
            "method": method,
        }

    def allocate_hrp(self, cov: np.ndarray, *, linkage_method: str = "single") -> dict[str, Any]:
        """Compute López de Prado (2016) Hierarchical Risk Parity portfolio weights."""
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        c = self._validate_covariance(cov)
        n = int(c.shape[0])
        if n == 1:
            w = np.array([1.0], dtype=np.float64)
            res = self._audit_portfolio(c, w, "hrp")
            res["seriation_order"] = [0]
            return res
        vols = np.sqrt(np.maximum(np.diag(c), 1e-18))
        corr = np.clip(c / np.outer(vols, vols), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)

        # Correlation distance metric d_{ij} = sqrt(0.5 * (1 - rho_{ij}))
        dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
        np.fill_diagonal(dist, 0.0)
        link = linkage(squareform(dist, checks=False), method=linkage_method)
        order = [int(i) for i in leaves_list(link)]

        # Permute covariance once so every recursive bisection operates on contiguous slices
        ord_arr = np.asarray(order, dtype=np.intp)
        c_ord = np.ascontiguousarray(c[np.ix_(ord_arr, ord_arr)])
        inv_diag_ord = 1.0 / np.maximum(np.diag(c_ord), 1e-18)
        w_ord = np.ones(n, dtype=np.float64)
        clusters: list[tuple[int, int]] = [(0, n)]
        while clusters:
            next_clusters: list[tuple[int, int]] = []
            for start, end in clusters:
                length = end - start
                if length <= 1:
                    continue
                mid = start + (length >> 1)

                ivp_l = inv_diag_ord[start:mid]
                ivp_l = ivp_l / float(np.sum(ivp_l))
                sub_l = c_ord[start:mid, start:mid]
                v_l = max(float(ivp_l @ (sub_l @ ivp_l)), 0.0)

                ivp_r = inv_diag_ord[mid:end]
                ivp_r = ivp_r / float(np.sum(ivp_r))
                sub_r = c_ord[mid:end, mid:end]
                v_r = max(float(ivp_r @ (sub_r @ ivp_r)), 0.0)

                denom_v = v_l + v_r
                alpha = 0.5 if denom_v <= 1e-18 else 1.0 - v_l / denom_v
                w_ord[start:mid] *= alpha
                w_ord[mid:end] *= 1.0 - alpha
                if mid - start > 1:
                    next_clusters.append((start, mid))
                if end - mid > 1:
                    next_clusters.append((mid, end))
            clusters = next_clusters

        w = np.empty(n, dtype=np.float64)
        w[ord_arr] = w_ord / float(np.sum(w_ord))
        res = self._audit_portfolio(c, w, "hrp")
        res["seriation_order"] = order
        return res

    def allocate_erc(
        self,
        cov: np.ndarray,
        *,
        risk_budgets: Sequence[float] | np.ndarray | None = None,
        max_iter: int = 80,
        tol: float = 1e-12,
    ) -> dict[str, Any]:
        """Compute exact convex Equal Risk Contribution (Spinu 2013) weights via damped Newton."""
        c = self._validate_covariance(cov)
        n = int(c.shape[0])
        if risk_budgets is None:
            b = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            b = np.asarray(risk_budgets, dtype=np.float64)
            if b.ndim != 1 or b.shape[0] != n:
                raise ValidationError(f"risk_budgets must be a 1D array of length {n}.")
            if not np.all(np.isfinite(b)) or np.any(b <= 0.0):
                raise ValidationError("risk_budgets must be finite and strictly positive.")
        b = b / float(np.sum(b))

        # Add a tiny Tikhonov ridge only when cov is singular or near-singular so the
        # Newton-log-barrier subproblem remains strictly convex; audit on the original cov.
        diag_c = np.diag(c)
        diag_scale = float(np.max(diag_c))
        eig_thresh = 1e-12 * max(diag_scale, 1.0)
        from scipy.linalg import cho_factor, cho_solve

        c_shift = c.copy()
        c_shift.flat[:: n + 1] -= eig_thresh
        try:
            cho_factor(c_shift, lower=True, check_finite=False)
            needs_ridge = False
        except np.linalg.LinAlgError:
            needs_ridge = True

        if needs_ridge:
            ridge = max(1e-8 * diag_scale, 1e-12)
            c_opt = c.copy()
            c_opt.flat[:: n + 1] += ridge
        else:
            c_opt = c

        # Solve strictly convex min_{y > 0} 0.5 y^T C y - sum_i b_i ln(y_i), then w = y / sum(y)
        # First-order optimality: (C y)_i - b_i / y_i = 0  <=>  y_i (C y)_i = b_i
        y = 1.0 / np.sqrt(np.maximum(np.diag(c_opt), 1e-18))
        cy = c_opt @ y
        y_scale = 1.0 / math.sqrt(max(float(np.dot(y, cy)), 1e-18))
        y *= y_scale
        cy *= y_scale

        hess = np.empty((n, n), dtype=np.float64)
        diag_stride = n + 1
        for _ in range(int(max_iter)):
            grad = cy - b / y
            if float(np.max(np.abs(grad))) < tol:
                break
            np.copyto(hess, c_opt)
            hess.flat[::diag_stride] += b / (y * y)
            try:
                cf = cho_factor(hess, lower=True, check_finite=False)
                step = cho_solve(cf, -grad, check_finite=False)
            except np.linalg.LinAlgError:
                damp = max(1e-8 * float(np.max(np.abs(np.diag(hess)))), 1e-12)
                hess.flat[::diag_stride] += damp
                step = np.linalg.solve(hess, -grad)
            # Backtracking line search preserving y > 0 with O(1) quadratic objective update
            alpha = 1.0
            while np.any(y + alpha * step <= 0.0):
                alpha *= 0.5
            cs = c_opt @ step
            ycy = float(np.dot(y, cy))
            ycs = float(np.dot(y, cs))
            scs = float(np.dot(step, cs))
            g_dot_s = float(np.dot(grad, step))
            f0 = 0.5 * ycy - float(np.dot(b, np.log(y)))
            while alpha > 1e-12:
                y_try = y + alpha * step
                quad_try = ycy + 2.0 * alpha * ycs + (alpha * alpha) * scs
                f_try = 0.5 * quad_try - float(np.dot(b, np.log(y_try)))
                if f_try <= f0 + 1e-4 * alpha * g_dot_s:
                    break
                alpha *= 0.5
            y = y + alpha * step
            cy = cy + alpha * cs

        w = y / float(np.sum(y))
        return self._audit_portfolio(c, w, "erc")
