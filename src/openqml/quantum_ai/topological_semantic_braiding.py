"""HQ-QID v11.0 Genesis — Topological Braiding Syntax & Non-Abelian Anyon Semantic Weaving.

Implements an original Yang-Baxter Semantic Braid-Group Parser & Fusion-Tree Meaning Invariant:
- Exact Fibonacci anyon left-associated fusion-tree Hilbert space H_N (dim = F_{N+1}).
- Exact F-matrix, R-matrix, Artin braid generators sigma_k, and Temperley-Lieb projectors P_k.
- Continuous Unitary Spectral Yang-Baxter operators R_check_k(theta) satisfying exact unitarity
  and spectral YBE: R_k(u) R_{k+1}(u+v) R_k(v) = R_{k+1}(v) R_k(u+v) R_{k+1}(u).
- Weighted Markov trace and exact Jones polynomial V_{M(w)}(e^{-2 pi i / 5}) invariant under
  Reidemeister II/III and Markov I/II moves.
- Topological fusion gap & local-perturbation immunity certification.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PHI: float = float((1.0 + np.sqrt(5.0)) / 2.0)
KAUFFMAN_A: complex = complex(np.exp(3j * np.pi / 5.0))
JONES_T: complex = complex(KAUFFMAN_A ** (-4))  # exp(-2j * pi / 5)


@dataclass(frozen=True, slots=True)
class BraidToken:
    """Maps a lexical token/concept to a signed strand crossing and optional spectral rapidity."""

    token: str
    strand: int
    orientation: int = 1
    rapidity: float | None = None


@dataclass(frozen=True, slots=True)
class FusionParseResult:
    """Output of the Yang-Baxter Semantic Braid-Group Parser."""

    state: np.ndarray
    channel_probs: dict[tuple[int, ...], float]
    total_charge_probs: tuple[float, float]
    dominant_channel: tuple[int, ...]
    topological_gap: float
    jones_invariant: complex
    writhe: int


def _admissible_trees(n_strands: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate admissible Fibonacci left-associated fusion trees (c_0=0, c_1=1, ..., c_N)."""
    if n_strands < 2:
        raise ValueError("n_strands must be >= 2.")
    trees: list[tuple[int, ...]] = [(0, 1)]
    for _ in range(2, n_strands + 1):
        nxt: list[tuple[int, ...]] = []
        for t in trees:
            if t[-1] == 0:
                nxt.append(t + (1,))
            else:
                nxt.append(t + (0,))
                nxt.append(t + (1,))
        trees = nxt
    return tuple(trees)


class FibonacciFusionSpace:
    """Exact left-associated fusion-tree Hilbert space H_N for N Fibonacci tau-anyons."""

    def __init__(self, n_strands: int) -> None:
        self.n_strands = int(n_strands)
        self._basis = _admissible_trees(self.n_strands)
        self._index = {b: i for i, b in enumerate(self._basis)}
        self._dim = len(self._basis)
        self._r1 = np.exp(-4j * np.pi / 5.0)
        self._rtau = np.exp(3j * np.pi / 5.0)
        inv_phi = 1.0 / PHI
        inv_sqrt_phi = 1.0 / np.sqrt(PHI)
        self._F = np.array([[inv_phi, inv_sqrt_phi], [inv_sqrt_phi, -inv_phi]], dtype=np.complex128)
        self._R = np.diag([self._r1, self._rtau]).astype(np.complex128)
        self._B = self._F @ self._R @ self._F.conj().T

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def basis(self) -> tuple[tuple[int, ...], ...]:
        return self._basis

    def f_matrix(self) -> np.ndarray:
        return self._F.copy()

    def r_matrix(self) -> np.ndarray:
        return self._R.copy()

    def braid_generator(self, k: int, inverse: bool = False) -> np.ndarray:
        """Return exact Artin braid generator sigma_k (1 <= k <= N-1) on H_N."""
        if not (1 <= k <= self.n_strands - 1):
            raise ValueError(f"Strand index k must be in [1, {self.n_strands - 1}].")
        mat = np.zeros((self._dim, self._dim), dtype=np.complex128)
        if k == 1:
            for idx, b in enumerate(self._basis):
                mat[idx, idx] = self._r1 if b[2] == 0 else self._rtau
        else:
            visited: set[int] = set()
            for idx, b in enumerate(self._basis):
                if idx in visited:
                    continue
                a, d = b[k - 1], b[k + 1]
                if a == 0 and d == 0:
                    mat[idx, idx] = self._r1
                    visited.add(idx)
                elif (a == 0 and d == 1) or (a == 1 and d == 0):
                    mat[idx, idx] = self._rtau
                    visited.add(idx)
                else:
                    # (a, d) == (1, 1): doublet {c_k = 0, c_k = 1}
                    b0 = b[:k] + (0,) + b[k + 1 :]
                    b1 = b[:k] + (1,) + b[k + 1 :]
                    i0, i1 = self._index[b0], self._index[b1]
                    mat[np.ix_([i0, i1], [i0, i1])] = self._B
                    visited.add(i0)
                    visited.add(i1)
        return mat.conj().T if inverse else mat

    def tl_projector(self, k: int) -> np.ndarray:
        """Exact orthogonal Temperley-Lieb vacuum projector P_k."""
        sig = self.braid_generator(k, inverse=False)
        eye = np.eye(self._dim, dtype=np.complex128)
        proj = (sig - self._rtau * eye) / (self._r1 - self._rtau)
        return 0.5 * (proj + proj.conj().T)

    def tl_generator(self, k: int) -> np.ndarray:
        """Temperley-Lieb generator e_k = phi * P_k satisfying e_k^2 = phi * e_k."""
        return PHI * self.tl_projector(k)

    def yang_baxter_gate(self, k: int, theta: float) -> np.ndarray:
        """Exact unitary spectral Yang-Baxter operator R_check_k(theta)."""
        gamma = np.pi / 5.0
        eye = np.eye(self._dim, dtype=np.complex128)
        ek = self.tl_generator(k)
        th = float(theta)
        if th >= 0.0:
            exp_m2 = np.exp(-2.0 * th)
            c0_t = (np.exp(1j * gamma) - exp_m2 * np.exp(-1j * gamma)) / 2j
            c1_t = (exp_m2 - 1.0) / 2j
        else:
            exp_p2 = np.exp(2.0 * th)
            c0_t = (exp_p2 * np.exp(1j * gamma) - np.exp(-1j * gamma)) / 2j
            c1_t = (1.0 - exp_p2) / 2j
        return (c0_t * eye + c1_t * ek) / abs(c0_t)

    def charge_projector(self, total_charge: int) -> np.ndarray:
        """Projector onto total fusion charge sector c_N in {0 (vacuum), 1 (tau)}."""
        if total_charge not in (0, 1):
            raise ValueError("total_charge must be 0 or 1.")
        diag = np.array(
            [1.0 if b[-1] == total_charge else 0.0 for b in self._basis], dtype=np.complex128
        )
        return np.diag(diag)

    def golden_chain_hamiltonian(self) -> np.ndarray:
        """Local Fibonacci golden-chain projector Hamiltonian H_GC = sum_k (I - P_k)."""
        eye = np.eye(self._dim, dtype=np.complex128)
        h_gc = np.zeros((self._dim, self._dim), dtype=np.complex128)
        for k in range(1, self.n_strands):
            h_gc += eye - self.tl_projector(k)
        return 0.5 * (h_gc + h_gc.conj().T)


class YangBaxterSemanticParser:
    """Compiles token sequences into non-Abelian braid unitaries & fusion-tree meaning
    invariants.
    """

    def __init__(
        self,
        n_strands: int,
        lexicon: dict[str, BraidToken] | None = None,
    ) -> None:
        self.space = FibonacciFusionSpace(n_strands)
        self.lexicon: dict[str, BraidToken] = dict(lexicon) if lexicon else {}

    def register_token(self, token: BraidToken) -> None:
        self.lexicon[token.token] = token

    def compile_word(self, tokens: Sequence[BraidToken]) -> tuple[np.ndarray, int]:
        """Compile token sequence into (unitary, writhe) on H_N."""
        u = np.eye(self.space.dim, dtype=np.complex128)
        writhe = 0
        for tok in tokens:
            if tok.rapidity is not None:
                gate = self.space.yang_baxter_gate(tok.strand, tok.rapidity)
            else:
                gate = self.space.braid_generator(tok.strand, inverse=(tok.orientation < 0))
            u = gate @ u
            writhe += 1 if tok.orientation >= 0 else -1
        return u, writhe

    def markov_trace(self, unitary: np.ndarray) -> complex:
        """Quantum-dimension-weighted Markov trace Tr_q(U) = Tr_{1}(U) + phi * Tr_{tau}(U)."""
        weights = np.array(
            [1.0 if b[-1] == 0 else PHI for b in self.space.basis], dtype=np.complex128
        )
        return complex(np.sum(weights * np.diag(unitary)))

    def jones_polynomial(self, tokens: Sequence[BraidToken]) -> complex:
        """Exact Jones semantic invariant V_{M(w)}(e^{-2 pi i / 5}) of the Markov closure."""
        u, wr = self.compile_word(tokens)
        return complex(((-(KAUFFMAN_A**3)) ** (-wr)) * self.markov_trace(u) / PHI)

    def parse(
        self,
        tokens: Sequence[BraidToken],
        initial_state: np.ndarray | None = None,
    ) -> FusionParseResult:
        """Evolve fusion-tree state via braid unitary and decode meaning via Born rule."""
        u, wr = self.compile_word(tokens)
        if initial_state is None:
            psi0 = np.zeros(self.space.dim, dtype=np.complex128)
            psi0[0] = 1.0
        else:
            psi0 = np.asarray(initial_state, dtype=np.complex128).ravel()
            psi0 = psi0 / max(float(np.linalg.norm(psi0)), 1e-15)
        psi = u @ psi0
        probs_arr = np.abs(psi) ** 2
        probs_arr = probs_arr / max(float(np.sum(probs_arr)), 1e-15)
        channel_probs = {b: float(p) for b, p in zip(self.space.basis, probs_arr, strict=False)}
        p0 = float(sum(p for b, p in zip(self.space.basis, probs_arr, strict=False) if b[-1] == 0))
        p1 = float(sum(p for b, p in zip(self.space.basis, probs_arr, strict=False) if b[-1] == 1))
        order = np.argsort(probs_arr)[::-1]
        dom = self.space.basis[int(order[0])]
        gap = (
            float(probs_arr[order[0]] - probs_arr[order[1]])
            if len(order) > 1
            else float(probs_arr[order[0]])
        )
        jones = complex(((-(KAUFFMAN_A**3)) ** (-wr)) * self.markov_trace(u) / PHI)
        return FusionParseResult(
            state=psi,
            channel_probs=channel_probs,
            total_charge_probs=(p0, p1),
            dominant_channel=dom,
            topological_gap=gap,
            jones_invariant=jones,
            writhe=wr,
        )

    def is_grammatically_equivalent(
        self,
        seq_a: Sequence[BraidToken],
        seq_b: Sequence[BraidToken],
        atol: float = 1e-12,
    ) -> bool:
        """Check exact braid-unitary equivalence (Reidemeister II/III / Yang-Baxter isotopy)."""
        ua, _ = self.compile_word(seq_a)
        ub, _ = self.compile_word(seq_b)
        return bool(np.linalg.norm(ua - ub, ord="fro") <= atol)

    @staticmethod
    def semantic_ambiguity_entropy(result: FusionParseResult) -> float:
        """Shannon entropy (bits) across fusion channels quantifying syntactic ambiguity."""
        p = np.array(list(result.channel_probs.values()), dtype=np.float64)
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log2(p)))


class TopologicalNoiseAnalyzer:
    """Certifies noise immunity and topological gap margins under local perturbations."""

    def __init__(self, space: FibonacciFusionSpace) -> None:
        self.space = space

    @staticmethod
    def topological_gap(state: np.ndarray) -> float:
        probs = np.sort(np.abs(state) ** 2)[::-1]
        return float(probs[0] - probs[1]) if probs.size > 1 else float(probs[0])

    def golden_chain_spectral_gap(self) -> float:
        evals = np.linalg.eigvalsh(self.space.golden_chain_hamiltonian())
        unique = [float(evals[0])]
        for v in evals[1:]:
            if abs(float(v) - unique[-1]) > 1e-10:
                unique.append(float(v))
        return float(unique[1] - unique[0]) if len(unique) > 1 else 0.0

    def perturb_braid_unitary(
        self,
        unitary: np.ndarray,
        epsilon: float,
        hermitian_noise: np.ndarray,
        sector_preserving: bool = False,
    ) -> np.ndarray:
        h = 0.5 * (hermitian_noise + hermitian_noise.conj().T)
        if sector_preserving:
            p0 = self.space.charge_projector(0)
            p1 = self.space.charge_projector(1)
            h = p0 @ h @ p0 + p1 @ h @ p1
        evals, evecs = np.linalg.eigh(h)
        u_noise = (evecs * np.exp(-1j * float(epsilon) * evals)) @ evecs.conj().T
        return u_noise @ unitary

    def evaluate_perturbation_immunity(
        self,
        state: np.ndarray,
        perturbed_state: np.ndarray,
    ) -> dict[str, float]:
        psi = state / max(float(np.linalg.norm(state)), 1e-15)
        phi = perturbed_state / max(float(np.linalg.norm(perturbed_state)), 1e-15)
        overlap = abs(np.vdot(psi, phi))
        trace_dist = float(np.sqrt(max(0.0, 1.0 - overlap**2)))
        p_orig = np.abs(psi) ** 2
        p_pert = np.abs(phi) ** 2
        p0_mask = np.array([b[-1] == 0 for b in self.space.basis], dtype=bool)
        leak = abs(float(np.sum(p_pert[p0_mask]) - np.sum(p_orig[p0_mask])))
        return {
            "trace_distance": trace_dist,
            "max_prob_shift": float(np.max(np.abs(p_pert - p_orig))),
            "channel_preserved": 1.0 if int(np.argmax(p_orig)) == int(np.argmax(p_pert)) else 0.0,
            "charge_leakage": leak,
        }


__all__ = [
    "PHI",
    "KAUFFMAN_A",
    "JONES_T",
    "BraidToken",
    "FusionParseResult",
    "FibonacciFusionSpace",
    "YangBaxterSemanticParser",
    "TopologicalNoiseAnalyzer",
]
