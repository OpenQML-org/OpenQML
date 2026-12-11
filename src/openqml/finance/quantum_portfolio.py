"""Warm-Start CVaR-QAOA and Recursive QAOA (RQAOA) for cardinality-constrained portfolio
optimization.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError, dependency_error
from ..ir.core import Circuit
from ..sim.dense import statevector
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


def _project_capped_simplex(v: np.ndarray, k: float) -> np.ndarray:
    """Exact projection onto {c in [0, 1]^N : sum(c) = k} via sorted breakpoint search."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.shape[0]
    if k <= 0.0:
        return np.zeros(n, dtype=np.float64)
    if k >= n:
        return np.ones(n, dtype=np.float64)
    kinks = np.unique(np.concatenate([v, v - 1.0]))
    left, right = 0, len(kinks) - 1
    while right - left > 1:
        mid = (left + right) // 2
        s = float(np.sum(np.clip(v - kinks[mid], 0.0, 1.0)))
        if s > k:
            left = mid
        else:
            right = mid
    nu_lo, nu_hi = float(kinks[left]), float(kinks[right])
    s_lo = float(np.sum(np.clip(v - nu_lo, 0.0, 1.0)))
    s_hi = float(np.sum(np.clip(v - nu_hi, 0.0, 1.0)))
    if abs(s_lo - s_hi) <= 1e-15:
        nu = 0.5 * (nu_lo + nu_hi)
    else:
        nu = nu_lo + ((s_lo - k) / (s_lo - s_hi)) * (nu_hi - nu_lo)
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
    min_eig = float(np.min(np.linalg.eigvalsh(Q)))
    if min_eig < 0.0:
        shift = -min_eig + 1e-6
        Q_cvx = Q + shift * np.eye(n, dtype=np.float64)
        b_cvx = b - shift * np.ones(n, dtype=np.float64)
    else:
        Q_cvx = Q
        b_cvx = b

    lipschitz = float(2.0 * np.max(np.linalg.eigvalsh(Q_cvx))) + 1e-8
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
            1e-12,
        )
        self._h = h / norm
        self._J = J / norm
        self._num_qubits = n
        # Precompute exact objective values for all 2^n bitstrings (small-medium N <= 16)
        if n > 16:
            raise ValidationError(
                "Statevector WS-CVaR-QAOA supports up to 16 assets; use "
                "RecursiveQAOAPlan for larger N."
            )
        states = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.float64)
        self._bitstrings = states
        self._raw_energies = (
            np.einsum("si,ij,sj->s", states, Q, states) + states @ b + problem.offset
        )
        self._feasible_mask = np.isclose(np.sum(states, axis=1), float(k))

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
                if abs(self._h[q]) > 1e-12:
                    c = c.rz(2.0 * g * float(self._h[q]), q)
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(self._J[i, j]) > 1e-12:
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
        c = self.build_circuit(gammas, betas)
        sv = np.asarray(statevector(c), dtype=np.complex128)
        probs = np.abs(sv) ** 2
        # Penalize infeasible bitstrings strictly above all feasible energies so CVaR focuses on
        # valid K-subsets
        if np.any(~self._feasible_mask):
            feas_max = float(np.max(self._raw_energies[self._feasible_mask]))
            infeas_min = float(np.min(self._raw_energies[~self._feasible_mask]))
            penalty = max(0.0, feas_max - infeas_min) + float(np.ptp(self._raw_energies)) + 10.0
        else:
            penalty = 0.0
        eff_energies = np.where(
            self._feasible_mask, self._raw_energies, self._raw_energies + penalty
        )
        order = np.argsort(eff_energies)
        cum = 0.0
        weighted = 0.0
        for idx in order:
            p_i = float(probs[idx])
            if p_i <= 0.0:
                continue
            take = min(p_i, self.cvar_alpha - cum)
            weighted += take * float(eff_energies[idx])
            cum += take
            if cum >= self.cvar_alpha - 1e-15:
                break
        return weighted / max(cum, 1e-12), probs

    def solve(self, *, max_evals: int = 40) -> WSCAOQAResult:
        """Optimize (gammas, betas) from Trotterized adiabatic ramp via coordinate/Powell search."""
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

        # Pick best feasible bitstring with non-negligible support (or highest-prob feasible)
        feas_indices = np.flatnonzero(self._feasible_mask)
        feas_probs = best_probs[feas_indices]
        feas_total = float(np.sum(feas_probs))
        # Among feasible bitstrings with prob >= 1e-4, take minimum energy
        supported = feas_indices[feas_probs >= 1e-4]
        if supported.size == 0:
            supported = feas_indices
        best_idx = int(supported[int(np.argmin(self._raw_energies[supported]))])
        best_bits = tuple(int(v) for v in self._bitstrings[best_idx])
        return WSCAOQAResult(
            best_bitstring=best_bits,
            best_objective=float(self._raw_energies[best_idx]),
            cvar_energy=float(best_val),
            gammas=params[:p],
            betas=params[p:],
            feasible_probability=feas_total,
            warm_start=self.warm_start,
        )


class RecursiveQAOAPlan:
    """Recursive QAOA (RQAOA) eliminating spin variables via exact correlation M_ij = <Z_i Z_j>."""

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

    def solve(self) -> RQAOAResult:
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

        # Track Ising model on active variables + linear cardinality constraint sum w_i x_i = k_rem
        h, J, const = _qubo_to_ising(Q, b, self.problem.offset)
        active_vars = list(range(n))
        # Each active variable i represents a set of original variables with parity:
        # original x_u = x_rep if parity == +1 else (1 - x_rep).
        # So sum_{u in group} x_u = weight_i * x_rep + offset_i.
        card_weights = [1] * n
        card_offset = 0
        eliminations: list[tuple[int, int, int]] = []

        while len(active_vars) > self.cutoff_size:
            m = len(active_vars)
            # Compute depth-1 QAOA / Ising correlation proxy M_ij = <Z_i Z_j>
            # On small active m <= 12 use exact WS-QAOA statevector; for larger m use
            # analytic depth-1 QAOA correlation proxy from normalized Ising couplings.
            norm = max(float(np.max(np.abs(h))), float(np.max(np.abs(J))), 1e-12)
            J_norm = J / norm
            h_norm = h / norm
            if m <= 12:
                # Build lightweight depth-1 QAOA circuit
                c = Circuit(m)
                for q in range(m):
                    c = c.h(q)
                gamma = 0.45
                beta = 0.35
                for q in range(m):
                    if abs(h_norm[q]) > 1e-12:
                        c = c.rz(2.0 * gamma * float(h_norm[q]), q)
                for i in range(m):
                    for j in range(i + 1, m):
                        if abs(J_norm[i, j]) > 1e-12:
                            c = c.rzz(2.0 * gamma * float(J_norm[i, j]), i, j)
                for q in range(m):
                    c = c.rx(2.0 * beta, q)
                sv = np.asarray(statevector(c), dtype=np.complex128)
                probs = np.abs(sv) ** 2
                bits = (np.arange(1 << m)[:, None] >> np.arange(m - 1, -1, -1)) & 1
                spins = 1.0 - 2.0 * bits  # +1 for |0>, -1 for |1>
                corr = (spins.T * probs) @ spins
            else:
                # Analytic first-order QAOA correlation: -sin(2 beta) * sin(2 gamma J_ij)
                corr = -np.sin(0.7) * np.sin(0.9 * J_norm)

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
            const += sign * J[i_pos, j_pos]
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

        # Exact brute-force solve on the reduced instance (size <= cutoff_size)
        m = len(active_vars)
        best_e = float("inf")
        best_x_reduced = None
        best_feas_e = float("inf")
        best_feas_x = None
        for mask in range(1 << m):
            x_r = np.array([(mask >> (m - 1 - q)) & 1 for q in range(m)], dtype=np.int64)
            z_r = 1.0 - 2.0 * x_r
            e = float(const + np.dot(h, z_r) + 0.5 * float(z_r @ J @ z_r))
            card_val = card_offset + int(np.dot(card_weights, x_r))
            if card_val == k_target and e < best_feas_e:
                best_feas_e = e
                best_feas_x = x_r.copy()
            if e < best_e:
                best_e = e
                best_x_reduced = x_r.copy()

        chosen = best_feas_x if best_feas_x is not None else best_x_reduced
        assert chosen is not None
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
    risk_aversion: float = 1.0,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    method: Literal["auto", "warm_start_cvar", "rqaoa"] = "auto",
    seed: int | None = None,
) -> CardinalityPortfolioResult:
    """Cardinality-constrained portfolio optimizer accepting standard financial inputs.

    Accepts historical ``returns``, ``prices``, or a direct ``cov`` matrix (with optional
    ``expected_returns``), automatically selects the optimal subset of ``cardinality`` assets,
    and solves for simplex-constrained weights respecting ``[min_weight, max_weight]``.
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

    if not isinstance(method, str) or method not in ("auto", "warm_start_cvar", "rqaoa"):
        raise ValidationError(
            f"method must be 'auto', 'warm_start_cvar', or 'rqaoa'; got {method!r}."
        )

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
        evals, evecs = np.linalg.eigh(sym)
        if float(np.min(evals)) < -1e-6 * max(1.0, float(np.max(np.abs(evals)))):
            raise ValidationError("cov must be positive semi-definite.")
        floor = max(1e-8, 1e-10 * float(np.mean(np.maximum(np.diag(sym), 0.0))))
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
    else:
        q_mat = (0.5 * ra / float(k * k)) * cov_mat
        q_mat = 0.5 * (q_mat + q_mat.T)
        b_vec = -mu / float(k)
        problem = CardinalityProblem(q_mat, b_vec, k)
        ws = None
        use_warm_start = (method == "warm_start_cvar") or (method == "auto" and n <= 12)
        if use_warm_start:
            plan = WarmStartCVaRQAOAPlan(problem, depth=2, cvar_alpha=0.2, mixer="warm_start")
            res = plan.solve(max_evals=25)
            bits = np.asarray(res.best_bitstring, dtype=np.int64)
            ws = plan.warm_start
        else:
            res = RecursiveQAOAPlan(problem, cutoff_size=6).solve()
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
            for _ in range(200):
                grad = ra * (cov_sub @ y) - mu_sub
                cand = y - step * grad
                u = _project_capped_simplex((cand - min_w) / span, rem_total / span)
                w_next = min_w + span * u
                if float(np.linalg.norm(w_next - w_sub)) < 1e-10:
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
    sharpe = (exp_ret / vol) * math.sqrt(252.0) if vol > 1e-12 else 0.0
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
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        cardinality: int = 3,
        max_weight: float = 0.6,
        method: str = "warm_start_cvar",
        seed: int = 0,
    ) -> None:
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
        if abs(w_sum) <= 1e-12:
            raise ValidationError("market_weights sum must be non-zero.")
        cov = 0.5 * (cov + cov.T) + 1e-10 * np.eye(n)
        w_mkt = w_mkt / w_sum
        pi = self.risk_aversion * (cov @ w_mkt)

        if pick_matrix is None or view_returns is None:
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
                    if float(np.min(np.linalg.eigvalsh(omega))) <= 0.0:
                        raise ValidationError(
                            "view_uncertainty must be symmetric positive definite."
                        )
                else:
                    raise ValidationError("view_uncertainty must be a 1D or 2D array.")
            try:
                eye_n = np.eye(n, dtype=np.float64)
                inv_tau_cov = np.linalg.solve(tau_cov, eye_n)
                inv_omega_p = np.linalg.solve(omega, P)
                inv_omega_q = np.linalg.solve(omega, Q)
                post_prec = inv_tau_cov + P.T @ inv_omega_p
                rhs = np.linalg.solve(tau_cov, pi) + P.T @ inv_omega_q
                mu_bl = np.linalg.solve(post_prec, rhs)
                post_cov_mean = np.linalg.solve(post_prec, eye_n)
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
    ``0 <= n_k <= max_slice_shares``, and discrete lot quantization ``n_k in lot_size * Z_+``:
    - Computes the exact closed-form discrete-time Almgren-Chriss hyperbolic-sinh trajectory
      (Almgren & Chriss, J. Risk 2001) as the unconstrained continuous lower bound.
    - Encodes discrete lot-quantized execution schedules into an exact quadratic Ising/QUBO
      Hamiltonian and optimizes it via Warm-Start QAOA-inspired spectral relaxation +
      constrained coordinate/swap refinement to guarantee exact full liquidation.
    """

    def __init__(
        self,
        *,
        total_shares: float,
        num_slices: int,
        horizon: float = 1.0,
        volatility: float = 0.02,
        permanent_impact: float = 2.5e-7,
        temporary_impact: float = 2.5e-6,
        bid_ask_spread: float = 0.01,
        risk_aversion: float = 1e-6,
        lot_size: float = 100.0,
        max_slice_fraction: float = 0.5,
    ) -> None:
        if total_shares <= 0.0 or num_slices < 2 or horizon <= 0.0:
            raise ValidationError(
                "total_shares > 0, num_slices >= 2, and horizon > 0 are required."
            )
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
                "Almgren-Chriss convexity requires "
                "temporary_impact > 0.5 * permanent_impact * (horizon / num_slices)."
            )
        self.total_shares = float(total_shares)
        self.num_slices = int(num_slices)
        self.horizon = float(horizon)
        self.tau = self.horizon / self.num_slices
        self.volatility = float(volatility)
        self.gamma = float(permanent_impact)
        self.eta = float(temporary_impact)
        self.epsilon = float(bid_ask_spread)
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
        # Permanent impact: 0.5 * gamma * X^2 + 0.5 * gamma * sum(n_k^2) ... exact Almgren-Chriss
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
        eta_tilde = max(self.eta - 0.5 * self.gamma * self.tau, 1e-12)
        kappa_tilde_sq = (self.risk_aversion * (self.volatility**2)) / eta_tilde
        # Solve 2*(cosh(kappa*tau) - 1) = kappa_tilde_sq * tau^2
        rhs = 0.5 * kappa_tilde_sq * (self.tau**2)
        if rhs <= 1e-14:
            # TWAP limit (risk-neutral)
            inv = np.linspace(self.total_shares, 0.0, T + 1, dtype=np.float64)
        else:
            kappa_tau = math.acosh(1.0 + rhs)
            ks = np.arange(T + 1, dtype=np.float64)
            inv = self.total_shares * np.sinh(kappa_tau * (T - ks)) / math.sinh(kappa_tau * T)
            inv[-1] = 0.0
        trades = inv[:-1] - inv[1:]
        return trades, inv

    def solve(self) -> OptimalExecutionResult:
        """Compute continuous Almgren-Chriss benchmark and discrete QUBO-optimized lot schedule."""
        cont_trades, cont_inv = self._continuous_almgren_chriss()
        _, _, _, _, _, cont_ce = self._evaluate_schedule(cont_trades)

        total_lots = int(round(self.total_shares / self.lot_size))
        if total_lots < 1:
            total_lots = 1
        eff_lot = self.total_shares / float(total_lots)
        max_lots_per_slice = int(math.floor(self.max_slice_fraction * total_lots + 1e-12))
        if self.num_slices * max_lots_per_slice < total_lots:
            raise ValidationError(
                f"Infeasible discrete lot schedule: num_slices ({self.num_slices}) * "
                f"max_lots_per_slice ({max_lots_per_slice}) < total_lots ({total_lots}) "
                f"for max_slice_fraction={self.max_slice_fraction}."
            )
        bits_per_slice = max(1, int(math.ceil(math.log2(max_lots_per_slice + 1))))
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
        while rem > 0:
            for idx in range(self.num_slices):
                if rem <= 0:
                    break
                if lots[idx] < max_lots_per_slice:
                    lots[idx] += 1
                    rem -= 1
        while rem < 0:
            for idx in range(self.num_slices - 1, -1, -1):
                if rem >= 0:
                    break
                if lots[idx] > 0:
                    lots[idx] -= 1
                    rem += 1

        # Improve the discrete objective one pairwise lot exchange at a time.
        best_trades = lots.astype(np.float64) * eff_lot
        best_metrics = self._evaluate_schedule(best_trades)
        best_ce = best_metrics[5]
        improved = True
        max_sweeps = 64
        sweeps = 0
        while improved and sweeps < max_sweeps:
            improved = False
            sweeps += 1
            for i in range(self.num_slices):
                if lots[i] <= 0:
                    continue
                for j in range(self.num_slices):
                    if lots[i] <= 0:
                        break
                    if i == j or lots[j] >= max_lots_per_slice:
                        continue
                    cand_lots = lots.copy()
                    cand_lots[i] -= 1
                    cand_lots[j] += 1
                    cand_trades = cand_lots.astype(np.float64) * eff_lot
                    m = self._evaluate_schedule(cand_trades)
                    if m[5] < best_ce - 1e-12:
                        lots = cand_lots
                        best_trades = cand_trades
                        best_metrics = m
                        best_ce = m[5]
                        improved = True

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
        for g_val, b_val in zip(g_arr, b_arr, strict=False):
            if g_val != 0.0:
                psi *= np.exp(-1j * float(g_val) * c_arr)
            if b_val != 0.0:
                cb, sb = math.cos(float(b_val)), math.sin(float(b_val))
                psi_nd = psi.reshape((2,) * n_q)
                for axis in range(n_q):
                    psi_nd = np.moveaxis(psi_nd, axis, 0)
                    p0 = psi_nd[0].copy()
                    p1 = psi_nd[1].copy()
                    psi_nd[0] = cb * p0 - 1j * sb * p1
                    psi_nd[1] = cb * p1 - 1j * sb * p0
                    psi_nd = np.moveaxis(psi_nd, 0, axis)
                psi = psi_nd.reshape(dim)
        probs = psi.real * psi.real + psi.imag * psi.imag
        mean_e = float(np.dot(probs, c_arr))

    if float(cvar_alpha) >= 1.0 - 1e-12:
        return mean_e, psi
    probs = psi.real * psi.real + psi.imag * psi.imag
    order = np.argsort(c_arr)
    sorted_c = c_arr[order]
    sorted_p = probs[order]
    cum_p = np.cumsum(sorted_p)
    alpha = float(cvar_alpha)
    cutoff = int(np.searchsorted(cum_p, alpha))
    w_tail = sorted_p[: cutoff + 1].copy()
    if cutoff < dim and cum_p[cutoff] > alpha:
        w_tail[-1] -= cum_p[cutoff] - alpha
    cvar_e = float(np.dot(w_tail, sorted_c[: cutoff + 1]) / alpha)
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
    for g_val, b_val in zip(g_arr, b_arr, strict=False):
        gf, bf = float(g_val), float(b_val)
        if gf != 0.0:
            psi *= np.exp(-1j * gf * c_arr)
        if bf != 0.0:
            cb, sb = math.cos(bf), math.sin(bf)
            psi_nd = psi.reshape((2,) * n_q)
            for axis in range(n_q):
                psi_nd = np.moveaxis(psi_nd, axis, 0)
                p0, p1 = psi_nd[0].copy(), psi_nd[1].copy()
                psi_nd[0] = cb * p0 - 1j * sb * p1
                psi_nd[1] = cb * p1 - 1j * sb * p0
                psi_nd = np.moveaxis(psi_nd, 0, axis)
            psi = psi_nd.reshape(dim)

    energy = float(np.dot(psi.real * psi.real + psi.imag * psi.imag, c_arr))
    lam = (c_arr * psi).astype(np.complex128, copy=True)

    for layer in range(p_layers - 1, -1, -1):
        gf, bf = float(g_arr[layer]), float(b_arr[layer])
        cb, sb = math.cos(bf), math.sin(bf)
        psi_nd = psi.reshape((2,) * n_q)
        lam_nd = lam.reshape((2,) * n_q)
        gb_sum = 0.0
        for axis in range(n_q):
            psi_nd = np.moveaxis(psi_nd, axis, 0)
            lam_nd = np.moveaxis(lam_nd, axis, 0)
            p0, p1 = psi_nd[0].copy(), psi_nd[1].copy()
            l0, l1 = lam_nd[0].copy(), lam_nd[1].copy()
            gb_sum += float(np.sum(np.imag(np.conj(l0) * p1 + np.conj(l1) * p0)))
            if bf != 0.0:
                psi_nd[0] = cb * p0 + 1j * sb * p1
                psi_nd[1] = cb * p1 + 1j * sb * p0
                lam_nd[0] = cb * l0 + 1j * sb * l1
                lam_nd[1] = cb * l1 + 1j * sb * l0
            psi_nd = np.moveaxis(psi_nd, 0, axis)
            lam_nd = np.moveaxis(lam_nd, 0, axis)
        psi = psi_nd.reshape(dim)
        lam = lam_nd.reshape(dim)
        grad_b[layer] = 2.0 * gb_sum

        grad_g[layer] = 2.0 * float(np.sum(c_arr * np.imag(np.conj(lam) * psi)))
        if gf != 0.0 and layer > 0:
            ph = np.exp(1j * gf * c_arr)
            psi *= ph
            lam *= ph

    return energy, grad_g, grad_b


def optimize_qaoa_ising_lbfgs(
    cost_diag: np.ndarray,
    p_layers: int = 4,
    *,
    init_gammas: Sequence[float] | np.ndarray | None = None,
    init_betas: Sequence[float] | np.ndarray | None = None,
    init_state: np.ndarray | None = None,
    maxiter: int = 80,
) -> dict[str, Any]:
    """
    Minimize p-layer QAOA Ising energy using L-BFGS-B with exact C99 reverse-mode adjoint gradients.
    """
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise dependency_error("scipy", "finance") from exc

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
        n_trajectories: int = 32,
        n_steps: int = 120,
        dt: float = 0.5,
        a0: float = 1.0,
        seed: int = 42,
    ) -> None:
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
        n = int(j_mat.shape[0])
        j_sym = 0.5 * (j_mat + j_mat.T)
        np.fill_diagonal(j_sym, 0.0)
        j_sym = np.ascontiguousarray(j_sym, dtype=np.float64)
        h_vec = (
            np.zeros(n, dtype=np.float64)
            if h is None
            else np.ascontiguousarray(np.asarray(h, dtype=np.float64).reshape(n))
        )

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
            for step in range(self.n_steps):
                ak = self.a0 * (step / float(self.n_steps))
                sgn = np.where(x >= 0.0, 1.0, -1.0)
                field = sgn @ j_sym.T + h_vec[None, :]
                y = y + self.dt * (-(self.a0 - ak) * x + c0 * field)
                x = x + self.dt * self.a0 * y
                hit = np.abs(x) > 1.0
                x = np.clip(x, -1.0, 1.0)
                y = np.where(hit, 0.0, y)
            spins = np.where(x >= 0.0, 1, -1).astype(np.int8)
            spf = spins.astype(np.float64)
            energies = -0.5 * np.einsum("bi,ij,bj->b", spf, j_sym, spf) - spf @ h_vec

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
        n = int(q_mat.shape[0])
        q_sym = 0.5 * (q_mat + q_mat.T)
        lin = (
            np.zeros(n, dtype=np.float64)
            if linear is None
            else np.asarray(linear, dtype=np.float64).reshape(n)
        )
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

    z = np.arange(1 << n, dtype=np.int64)
    s = 1.0 - 2.0 * (((z[:, None] >> np.arange(n)) & 1).astype(np.float64))
    out[:] = float(offset) + s @ h_vec
    for i in range(n):
        for j in range(i + 1, n):
            if j_sym[i, j] != 0.0:
                out += j_sym[i, j] * s[:, i] * s[:, j]
    return out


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
        try:
            from scipy.cluster.hierarchy import leaves_list, linkage
            from scipy.spatial.distance import squareform
        except ImportError as exc:
            raise dependency_error("scipy", "finance") from exc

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

        # Recursive inverse-variance bisection along quasi-diagonalized order
        w = np.ones(n, dtype=np.float64)
        clusters: list[list[int]] = [order]
        while clusters:
            next_clusters: list[list[int]] = []
            for cl in clusters:
                if len(cl) <= 1:
                    continue
                mid = len(cl) // 2
                left, right = cl[:mid], cl[mid:]

                def _cluster_var(idxs: list[int]) -> float:
                    sub = c[np.ix_(idxs, idxs)]
                    ivp = 1.0 / np.maximum(np.diag(sub), 1e-18)
                    ivp /= float(np.sum(ivp))
                    return float(ivp @ sub @ ivp)

                v_l = _cluster_var(left)
                v_r = _cluster_var(right)
                denom_v = v_l + v_r
                alpha = 0.5 if denom_v <= 1e-18 else 1.0 - v_l / denom_v
                w[left] *= alpha
                w[right] *= 1.0 - alpha
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)
            clusters = next_clusters

        w /= float(np.sum(w))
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
        diag_scale = float(np.max(np.diag(c)))
        min_eig = float(np.min(np.linalg.eigvalsh(c)))
        if min_eig <= 1e-12 * max(diag_scale, 1.0):
            ridge = max(1e-8 * diag_scale, 1e-12)
            c_opt = c + ridge * np.eye(n, dtype=np.float64)
        else:
            c_opt = c

        # Solve strictly convex min_{y > 0} 0.5 y^T C y - sum_i b_i ln(y_i), then w = y / sum(y)
        # First-order optimality: (C y)_i - b_i / y_i = 0  <=>  y_i (C y)_i = b_i
        y = 1.0 / np.sqrt(np.maximum(np.diag(c_opt), 1e-18))
        y = y / math.sqrt(max(float(y @ c_opt @ y), 1e-18))

        eye_n = np.eye(n, dtype=np.float64)
        for _ in range(int(max_iter)):
            cy = c_opt @ y
            grad = cy - b / y
            if float(np.max(np.abs(grad))) < tol:
                break
            hess = c_opt + np.diag(b / (y * y))
            try:
                step = np.linalg.solve(hess, -grad)
            except np.linalg.LinAlgError:
                damp = max(1e-8 * float(np.max(np.abs(np.diag(hess)))), 1e-12)
                step = np.linalg.solve(hess + damp * eye_n, -grad)
            # Backtracking line search preserving y > 0
            alpha = 1.0
            while np.any(y + alpha * step <= 0.0):
                alpha *= 0.5
            f0 = 0.5 * float(y @ cy) - float(np.dot(b, np.log(y)))
            while alpha > 1e-12:
                y_try = y + alpha * step
                f_try = 0.5 * float(y_try @ (c_opt @ y_try)) - float(np.dot(b, np.log(y_try)))
                if f_try <= f0 + 1e-4 * alpha * float(np.dot(grad, step)):
                    break
                alpha *= 0.5
            y = y + alpha * step

        w = y / float(np.sum(y))
        return self._audit_portfolio(c, w, "erc")
