"""HQ-QID v14.0 Pillar 22: Mermin-Peres Magic Square & GHZ Pseudo-Telepathy Consensus.

Implements exact zero-communication multi-agent quantum coordination via:
1. Mermin-Peres 3x3 Magic Square Game on shared 4-qubit resource |Phi+>^{otimes 2},
   achieving exact P_win = 1.0000000000 across all 9 (row, col) pairs vs classical LHV 8/9.
2. 3-Party GHZ-Mermin All-vs-Nothing Nonlocal Game on |GHZ> = (|000>+|111>)/sqrt(2),
   achieving exact P_win = 1.0000000000 across all 4 promise inputs vs classical LHV 3/4.
3. Single-shot projective Born-collapse zero-communication consensus across agents.

Grounded in 2025-2026 frontier research:
- Lorian & Avron, arXiv:2610.06534 (The Mermin-Peres Magic Square Game With Three or More Players)
- Essayag & Zabokritskiy, arXiv:2612.01489 (Self-Testing n-1 Bell Pairs with a 2xn Magic Rectangle)
- Lalonde, arXiv:2608.05378 (Maximally entangled states are not complete for pseudo-telepathy)
- Homa, Bodor & Bernad, arXiv:2509.18033 (Quantitative comparison of pseudo-telepathy games and
Bell inequalities)
- Majhi & Paul, arXiv:2512.09699 (Device Independent Quantum Secret Sharing Using Multiparty
Pseudo-telepathy)
- Natur & Pereg, arXiv:2608.09540 (Quantum Coordination and Nonlocal Games: Theory and Applications)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PseudoTelepathyResult:
    """Exact verification metrics for Mermin-Peres & GHZ-Mermin pseudo-telepathy."""

    mp_algebra_err: float
    mp_mean_win_prob: float
    mp_min_win_prob: float
    mp_classical_ceiling: float
    ghz_mean_win_prob: float
    ghz_min_win_prob: float
    ghz_classical_ceiling: float
    born_consensus_hits: int
    born_consensus_total: int
    no_signaling_err: float


class PseudoTelepathyConsensusEngine:
    """Zero-communication entangled multi-agent consensus via nonlocal games."""

    def __init__(self) -> None:
        self.I2 = np.eye(2, dtype=np.complex128)
        self.X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        self.Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        self.Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        self.I4 = np.eye(4, dtype=np.complex128)

        # 3x3 Mermin-Peres table: row prods = +I4, col 0,1 = +I4, col 2 = -I4
        self.mp_table: list[list[np.ndarray]] = [
            [np.kron(self.X, self.I2), np.kron(self.I2, self.X), np.kron(self.X, self.X)],
            [np.kron(self.I2, self.Z), np.kron(self.Z, self.I2), np.kron(self.Z, self.Z)],
            [np.kron(self.X, self.Z), np.kron(self.Z, self.X), np.kron(self.Y, self.Y)],
        ]
        # Shared 4-qubit resource |Phi+>_{A1 B1} (x) |Phi+>_{A2 B2} in (A1,A2) x (B1,B2) matrix form
        self.M_AB = 0.5 * self.I4

        self.row_projs: list[dict[tuple[int, int, int], np.ndarray]] = [
            self._spectral_projectors(self.mp_table[r], +1) for r in range(3)
        ]
        self.col_projs: list[dict[tuple[int, int, int], np.ndarray]] = [
            self._spectral_projectors(
                [self.mp_table[0][c], self.mp_table[1][c], self.mp_table[2][c]],
                -1 if c == 2 else +1,
            )
            for c in range(3)
        ]

        self.ghz_state = np.zeros(8, dtype=np.complex128)
        self.ghz_state[0] = self.ghz_state[7] = 1.0 / np.sqrt(2.0)

    def _spectral_projectors(
        self, ops: list[np.ndarray], parity: int
    ) -> dict[tuple[int, int, int], np.ndarray]:
        o0, o1, o2 = ops
        projs: dict[tuple[int, int, int], np.ndarray] = {}
        for s0 in (+1, -1):
            for s1 in (+1, -1):
                s2 = parity * s0 * s1
                projs[(s0, s1, s2)] = (
                    0.125 * (self.I4 + s0 * o0) @ (self.I4 + s1 * o1) @ (self.I4 + s2 * o2)
                )
        return projs

    def verify_mp_algebra(self) -> float:
        """Verify commutation and exact row/col algebraic products in Mermin-Peres square."""
        max_err = 0.0
        for r in range(3):
            prod = self.mp_table[r][0] @ self.mp_table[r][1] @ self.mp_table[r][2]
            max_err = max(max_err, float(np.max(np.abs(prod - self.I4))))
            for i in range(3):
                for j in range(i + 1, 3):
                    comm = (
                        self.mp_table[r][i] @ self.mp_table[r][j]
                        - self.mp_table[r][j] @ self.mp_table[r][i]
                    )
                    max_err = max(max_err, float(np.max(np.abs(comm))))

        for c in range(3):
            expected = -self.I4 if c == 2 else self.I4
            prod = self.mp_table[0][c] @ self.mp_table[1][c] @ self.mp_table[2][c]
            max_err = max(max_err, float(np.max(np.abs(prod - expected))))
            for i in range(3):
                for j in range(i + 1, 3):
                    comm = (
                        self.mp_table[i][c] @ self.mp_table[j][c]
                        - self.mp_table[j][c] @ self.mp_table[i][c]
                    )
                    max_err = max(max_err, float(np.max(np.abs(comm))))
        return max_err

    def born_collapse_mp_round(
        self, r: int, c: int, rng: np.random.Generator
    ) -> tuple[tuple[int, int, int], tuple[int, int, int], bool]:
        """Execute single-shot projective Born collapse for Mermin-Peres pair (r, c)."""
        outcomes: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        probs: list[float] = []
        for a_vec, p_a in self.row_projs[r].items():
            for b_vec, p_b in self.col_projs[c].items():
                post_m = p_a @ self.M_AB @ p_b.T
                prob = float(np.vdot(post_m, post_m).real)
                if prob > 1e-15:
                    outcomes.append((a_vec, b_vec))
                    probs.append(prob)
        prob_arr = np.asarray(probs, dtype=np.float64)
        prob_arr /= prob_arr.sum()
        idx = int(rng.choice(len(outcomes), p=prob_arr))
        a_vec, b_vec = outcomes[idx]
        return a_vec, b_vec, (a_vec[c] == b_vec[r])

    def run_consensus_audit(self, seed: int = 42) -> PseudoTelepathyResult:
        """Verify Mermin-Peres (9/9), GHZ-Mermin (4/4), no-signaling, and Born collapse."""
        alg_err = self.verify_mp_algebra()

        # 1. Exact Mermin-Peres win probabilities across all 9 (r, c) pairs + no-signaling check
        mp_wins = np.zeros((3, 3), dtype=np.float64)
        marginals_a: dict[tuple[int, int], np.ndarray] = {}
        for r in range(3):
            for c in range(3):
                p_win = 0.0
                marg_a = []
                for a_vec, p_a in self.row_projs[r].items():
                    p_a_sum = 0.0
                    for b_vec, p_b in self.col_projs[c].items():
                        prob = float(np.vdot(self.M_AB, p_a @ self.M_AB @ p_b.T).real)
                        p_a_sum += prob
                        if a_vec[c] == b_vec[r]:
                            p_win += prob
                    marg_a.append(p_a_sum)
                mp_wins[r, c] = p_win
                marginals_a[(r, c)] = np.asarray(marg_a, dtype=np.float64)

        no_sig_err = 0.0
        for r in range(3):
            for c in (1, 2):
                no_sig_err = max(
                    no_sig_err, float(np.max(np.abs(marginals_a[(r, 0)] - marginals_a[(r, c)])))
                )

        # 2. Exact 3-party GHZ-Mermin win probabilities across all 4 promise inputs
        ghz_obs = {0: self.X, 1: self.Y}
        ghz_inputs = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        ghz_wins: list[float] = []
        for inp in ghz_inputs:
            x, y, z = inp
            target_parity = +1 if inp == (0, 0, 0) else -1
            oa, ob, oc = ghz_obs[x], ghz_obs[y], ghz_obs[z]
            p_win = 0.0
            for a in (+1, -1):
                pa = 0.5 * (self.I2 + a * oa)
                for b in (+1, -1):
                    pb = 0.5 * (self.I2 + b * ob)
                    for c_val in (+1, -1):
                        pc = 0.5 * (self.I2 + c_val * oc)
                        p_joint = np.kron(np.kron(pa, pb), pc)
                        prob = float(np.vdot(self.ghz_state, p_joint @ self.ghz_state).real)
                        if a * b * c_val == target_parity:
                            p_win += prob
            ghz_wins.append(p_win)

        # 3. Single-shot Born collapse consensus across all 9 pairs
        rng = np.random.default_rng(seed)
        hits = sum(
            1 for r in range(3) for c in range(3) if self.born_collapse_mp_round(r, c, rng)[2]
        )

        return PseudoTelepathyResult(
            mp_algebra_err=alg_err,
            mp_mean_win_prob=float(mp_wins.mean()),
            mp_min_win_prob=float(mp_wins.min()),
            mp_classical_ceiling=8.0 / 9.0,
            ghz_mean_win_prob=float(np.mean(ghz_wins)),
            ghz_min_win_prob=float(np.min(ghz_wins)),
            ghz_classical_ceiling=0.75,
            born_consensus_hits=hits,
            born_consensus_total=9,
            no_signaling_err=no_sig_err,
        )


__all__ = ["PseudoTelepathyResult", "PseudoTelepathyConsensusEngine"]
