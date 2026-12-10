"""Warm-Start CVaR-QAOA and Recursive QAOA (RQAOA) for cardinality-constrained portfolio
optimization.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError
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
        if n <= 12:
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
