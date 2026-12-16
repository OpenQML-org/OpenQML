"""Non-Abelian Fibonacci Anyon Topological Braiding & Hastings-Haah Honeycomb Floquet QEC Code.

Implements 2025-2026 breakthroughs in topological and dynamical fault-tolerant quantum computing:
- Exact golden-ratio Fibonacci anyon F-matrix, R-matrix, elementary braid generators
sigma_1/sigma_2,
  exhaustive 512-tuple Pentagon & 64-tuple (+/-) Hexagon closure, and Artin Yang-Baxter relation
  (arXiv:2610.37552, arXiv:2506.21643)
- Pure-NumPy GF(2) Hastings-Haah Honeycomb Floquet dynamical QEC code with period-3 XX/YY/ZZ
  2-body edge schedules, constant ISG rank, period-3 e<->m logical automorphism, exact period-6
  closure, and topological syndrome detection (Quantum 10, 2293 (Dec 2026); arXiv:2606.09678;
  arXiv:2507.08069; arXiv:2504.19041)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FibonacciAlgebraResult:
    """Exact verification metrics of the Fibonacci modular tensor category."""

    golden_ratio: float
    f_unitarity_err: float
    f_involution_err: float
    pentagon_max_err: float
    hexagon_plus_max_err: float
    hexagon_minus_max_err: float
    yang_baxter_err: float
    torsion_order10_err: float


@dataclass(frozen=True, slots=True)
class FloquetCycleResult:
    """Verification metrics across a full 6-round Honeycomb Floquet QEC cycle."""

    n_qubits: int
    k_logical: int
    isg_ranks: tuple[int, int, int]
    all_plaquettes_commute_with_checks: bool
    symplectic_gram_preserved: bool
    period3_automorphism_nontrivial: bool
    period6_closure_exact: bool
    single_error_plaquette_weight: int


def fibonacci_f_r_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Return exact Fibonacci anyon F-matrix and R-matrix in the {|1>, |tau>} fusion basis."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    inv_phi = 1.0 / phi
    inv_sqrt_phi = 1.0 / np.sqrt(phi)
    F = np.array(
        [[inv_phi, inv_sqrt_phi], [inv_sqrt_phi, -inv_phi]],
        dtype=np.complex128,
    )
    R = np.diag(
        np.array([np.exp(-4j * np.pi / 5.0), np.exp(3j * np.pi / 5.0)], dtype=np.complex128)
    )
    return F, R


def fibonacci_braid_generators() -> tuple[np.ndarray, np.ndarray]:
    """Return elementary single-qubit Fibonacci braid generators sigma_1 = R and sigma_2 = F R
    F^dag.
    """
    F, R = fibonacci_f_r_matrices()
    sigma_1 = R
    sigma_2 = F @ R @ F.conj().T
    return sigma_1, sigma_2


def _fib_admissible(a: int, b: int, c: int) -> bool:
    """Fusion rules for {0: vacuum 1, 1: tau}: 1x1=1, 1xtau=tau, taux1=tau, tauxtau=1+tau."""
    if a == 0:
        return b == c
    if b == 0:
        return a == c
    return True  # tau x tau -> 1 or tau


def _fib_F_entry(a: int, b: int, c: int, d: int, e: int, f: int, F_mat: np.ndarray) -> complex:
    """Entry [F^{abc}_d]_{ef} in the Fibonacci modular tensor category."""
    if not (
        _fib_admissible(a, b, e)
        and _fib_admissible(e, c, d)
        and _fib_admissible(b, c, f)
        and _fib_admissible(a, f, d)
    ):
        return 0.0j
    if a == 1 and b == 1 and c == 1 and d == 1:
        return complex(F_mat[e, f])
    return 1.0 + 0.0j


def _fib_R_entry(a: int, b: int, c: int, R_mat: np.ndarray) -> complex:
    if not _fib_admissible(a, b, c):
        return 0.0j
    if a == 1 and b == 1:
        return complex(R_mat[c, c])
    return 1.0 + 0.0j


def verify_fibonacci_pentagon_hexagon() -> FibonacciAlgebraResult:
    """Exhaustively verify all 512 Pentagon tuples, 64 (+/-) Hexagon tuples, Yang-Baxter, and
    torsion.
    """
    phi = float(0.5 * (1.0 + np.sqrt(5.0)))
    F, R = fibonacci_f_r_matrices()
    s1, s2 = fibonacci_braid_generators()
    eye2 = np.eye(2, dtype=np.complex128)

    f_unitarity_err = float(np.linalg.norm(F @ F.conj().T - eye2))
    f_involution_err = float(np.linalg.norm(F @ F - eye2))

    # Exhaustive 512-tuple Pentagon check
    pent_err = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for d in (0, 1):
                    for e in (0, 1):
                        for f in (0, 1):
                            for g in (0, 1):
                                for k in (0, 1):
                                    for channel in (0, 1):
                                        lhs = _fib_F_entry(
                                            f, c, d, e, g, channel, F
                                        ) * _fib_F_entry(a, b, channel, e, f, k, F)
                                        rhs = 0.0j
                                        for h in (0, 1):
                                            rhs += (
                                                _fib_F_entry(a, b, c, g, f, h, F)
                                                * _fib_F_entry(a, h, d, e, g, k, F)
                                                * _fib_F_entry(b, c, d, k, h, channel, F)
                                            )
                                        pent_err = max(pent_err, abs(lhs - rhs))

    # Exhaustive 64-tuple (+) and (-) Hexagon checks
    hex_plus_err = 0.0
    hex_minus_err = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for d in (0, 1):
                    for e in (0, 1):
                        for g in (0, 1):
                            lhs_p = (
                                _fib_R_entry(c, a, e, R)
                                * _fib_F_entry(a, c, b, d, e, g, F)
                                * _fib_R_entry(c, b, g, R)
                            )
                            rhs_p = 0.0j
                            for f in (0, 1):
                                rhs_p += (
                                    _fib_F_entry(c, a, b, d, e, f, F)
                                    * _fib_R_entry(c, f, d, R)
                                    * _fib_F_entry(a, b, c, d, f, g, F)
                                )
                            hex_plus_err = max(hex_plus_err, abs(lhs_p - rhs_p))

                            ra = _fib_R_entry(a, c, e, R)
                            rb = _fib_R_entry(b, c, g, R)
                            lhs_m = (
                                (np.conj(ra) if ra != 0 else 0.0j)
                                * _fib_F_entry(a, c, b, d, e, g, F)
                                * (np.conj(rb) if rb != 0 else 0.0j)
                            )
                            rhs_m = 0.0j
                            for f in (0, 1):
                                rf = _fib_R_entry(f, c, d, R)
                                rhs_m += (
                                    _fib_F_entry(c, a, b, d, e, f, F)
                                    * (np.conj(rf) if rf != 0 else 0.0j)
                                    * _fib_F_entry(a, b, c, d, f, g, F)
                                )
                            hex_minus_err = max(hex_minus_err, abs(lhs_m - rhs_m))

    yb_err = float(np.linalg.norm(s1 @ s2 @ s1 - s2 @ s1 @ s2))
    torsion_err = float(
        max(
            np.linalg.norm(np.linalg.matrix_power(s1, 10) - eye2),
            np.linalg.norm(np.linalg.matrix_power(s2, 10) - eye2),
        )
    )
    return FibonacciAlgebraResult(
        golden_ratio=phi,
        f_unitarity_err=f_unitarity_err,
        f_involution_err=f_involution_err,
        pentagon_max_err=float(pent_err),
        hexagon_plus_max_err=float(hex_plus_err),
        hexagon_minus_max_err=float(hex_minus_err),
        yang_baxter_err=yb_err,
        torsion_order10_err=torsion_err,
    )


class HoneycombFloquetCode:
    """Pure-NumPy GF(2) Hastings-Haah Honeycomb Floquet Dynamical QEC Code on an Lx x Ly torus."""

    def __init__(self, lx: int = 3, ly: int = 3) -> None:
        if lx % 3 != 0 or ly % 3 != 0 or lx < 3 or ly < 3:
            raise ValueError("3-colorable hexagonal torus requires lx, ly >= 3 divisible by 3")
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_qubits = 2 * self.lx * self.ly
        self.color_pauli = {0: "X", 1: "Y", 2: "Z"}
        self.edges_by_color: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: []}
        self.plaquettes: list[tuple[int, np.ndarray]] = []

        for u in range(self.lx):
            for v in range(self.ly):
                c = (u - v) % 3
                verts = [
                    self._q(u, v, 0),
                    self._q(u, v, 1),
                    self._q(u - 1, v, 0),
                    self._q(u - 1, v + 1, 1),
                    self._q(u - 1, v + 1, 0),
                    self._q(u, v + 1, 1),
                ]
                self.plaquettes.append((c, self.pauli_vec(verts, self.color_pauli[c])))
                a = self._q(u, v, 0)
                self.edges_by_color[(u + 1 - v) % 3].append((a, self._q(u, v, 1)))
                self.edges_by_color[(u + 2 - v) % 3].append((a, self._q(u, v + 1, 1)))
                self.edges_by_color[(u - v) % 3].append((a, self._q(u + 1, v, 1)))

        self.checks = {
            c: [self.pauli_vec(e, self.color_pauli[c]) for e in self.edges_by_color[c]]
            for c in (0, 1, 2)
        }
        z = np.zeros((self.n_qubits, self.n_qubits), dtype=np.uint8)
        eye = np.eye(self.n_qubits, dtype=np.uint8)
        self.omega = np.block([[z, eye], [eye, z]])

    def _q(self, u: int, v: int, sub: int) -> int:
        return 2 * ((u % self.lx) * self.ly + (v % self.ly)) + sub

    def pauli_vec(self, qubits: list[int] | tuple[int, ...], ptype: str) -> np.ndarray:
        v = np.zeros(2 * self.n_qubits, dtype=np.uint8)
        for q in qubits:
            if ptype in ("X", "Y"):
                v[q] = 1
            if ptype in ("Z", "Y"):
                v[self.n_qubits + q] = 1
        return v

    def symp(self, a: np.ndarray, b: np.ndarray) -> int:
        n = self.n_qubits
        return int((np.dot(a[:n], b[n:]) + np.dot(a[n:], b[:n])) % 2)

    @staticmethod
    def gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
        M = np.array(mat, dtype=np.uint8) % 2
        pivs: list[int] = []
        r = 0
        for c in range(M.shape[1]):
            if r >= M.shape[0]:
                break
            idx = np.where(M[r:, c] == 1)[0]
            if len(idx) == 0:
                continue
            p = r + int(idx[0])
            if p != r:
                M[[r, p]] = M[[p, r]]
            mask = M[:, c] == 1
            mask[r] = False
            M[mask] ^= M[r]
            pivs.append(c)
            r += 1
        return M, pivs

    def isg(self, r: int) -> np.ndarray:
        return np.array([p for _, p in self.plaquettes] + self.checks[r % 3], dtype=np.uint8)

    def isg_rank(self, r: int) -> int:
        return len(self.gf2_rref(self.isg(r))[1])

    def in_isg(self, vec: np.ndarray, r: int) -> bool:
        G = self.isg(r)
        return len(self.gf2_rref(np.vstack([G, vec]))[1]) == len(self.gf2_rref(G)[1])

    def logical_basis(self, r: int = 0) -> list[np.ndarray]:
        G = self.isg(r)
        M, pivs = self.gf2_rref((G @ self.omega) % 2)
        free = [c for c in range(2 * self.n_qubits) if c not in pivs]
        basis: list[np.ndarray] = []
        cur = G.copy()
        for fc in free:
            v = np.zeros(2 * self.n_qubits, dtype=np.uint8)
            v[fc] = 1
            for i, pc in enumerate(pivs):
                v[pc] = M[i, fc]
            if len(self.gf2_rref(np.vstack([cur, v]))[1]) > len(self.gf2_rref(cur)[1]):
                basis.append(v)
                cur = np.vstack([cur, v])
        return basis

    def evolve_logical(self, logical_op: np.ndarray, r_from: int) -> np.ndarray:
        prev_c = self.checks[r_from % 3]
        next_c = self.checks[(r_from + 1) % 3]
        A = np.array([[self.symp(nc, pc) for pc in prev_c] for nc in next_c], dtype=np.uint8)
        b = np.array([self.symp(nc, logical_op) for nc in next_c], dtype=np.uint8)
        aug, pivs = self.gf2_rref(np.hstack([A, b[:, None]]))
        alpha = np.zeros(len(prev_c), dtype=np.uint8)
        for i, pc in enumerate(pivs):
            alpha[pc] = aug[i, -1]
        L_new = logical_op.copy()
        for i, a in enumerate(alpha):
            if a:
                L_new ^= prev_c[i]
        return L_new

    def syndrome(self, err: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
        plaq_syn = np.array([self.symp(p, err) for _, p in self.plaquettes], dtype=np.uint8)
        edge_syn = np.array([self.symp(ch, err) for ch in self.checks[r % 3]], dtype=np.uint8)
        return plaq_syn, edge_syn

    def verify_full_cycle(self) -> FloquetCycleResult:
        """Verify ISG ranks, commutation, symplectic Gram invariance, period-3 swap, and period-6
        closure.
        """
        ranks = (self.isg_rank(0), self.isg_rank(1), self.isg_rank(2))
        all_comm = all(
            self.symp(p, ch) == 0
            for _, p in self.plaquettes
            for c in (0, 1, 2)
            for ch in self.checks[c]
        )

        L0 = self.logical_basis(0)
        gram0 = np.array([[self.symp(a, b) for b in L0] for a in L0], dtype=np.uint8)

        L_curr = [v.copy() for v in L0]
        gram_ok = True
        L3: list[np.ndarray] = []
        for r in range(6):
            L_curr = [self.evolve_logical(v, r) for v in L_curr]
            gram_r = np.array([[self.symp(a, b) for b in L_curr] for a in L_curr], dtype=np.uint8)
            if not np.array_equal(gram_r, gram0):
                gram_ok = False
            if r == 2:
                L3 = [v.copy() for v in L_curr]

        period3_nontrivial = all(not self.in_isg(L3[i] ^ L0[i], 0) for i in range(len(L0)))
        period6_closed = all(self.in_isg(L_curr[i] ^ L0[i], 0) for i in range(len(L0)))

        err_x0 = self.pauli_vec([0], "X")
        p_syn, _ = self.syndrome(err_x0, 0)
        return FloquetCycleResult(
            n_qubits=self.n_qubits,
            k_logical=self.n_qubits - ranks[0],
            isg_ranks=ranks,
            all_plaquettes_commute_with_checks=all_comm,
            symplectic_gram_preserved=gram_ok,
            period3_automorphism_nontrivial=period3_nontrivial,
            period6_closure_exact=period6_closed,
            single_error_plaquette_weight=int(np.sum(p_syn)),
        )


__all__ = [
    "FibonacciAlgebraResult",
    "FloquetCycleResult",
    "HoneycombFloquetCode",
    "fibonacci_braid_generators",
    "fibonacci_f_r_matrices",
    "verify_fibonacci_pentagon_hexagon",
]
