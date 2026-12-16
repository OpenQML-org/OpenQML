"""HQ-QID v10.0 Apex — All-Quantum Pragmatics, Conceptual Blending & Superposition Scope Parsing.

Implements 2025-2026 SOTA breakthroughs & original quantum linguistic mechanisms:
- Bipartite Entangled Conceptual Blending & Metaphor Emergence with Semantic CHSH Witness
  (arXiv:2505.02038; arXiv:2510.24509)
- Non-Markovian Pragmatic Implicature & Irony Resolution via Multi-Time Quantum Process Combs
  and Causal-Break Response Matrix SVD (arXiv:2509.07661; arXiv:2610.10684; arXiv:2603.20381)
- Non-Commuting Quantifier Scope & Syntactic Superposition Parser (EN/ZH structural ambiguity)
  using unitary phase reflections and Born-rule disambiguation with zero classical softmax
  (arXiv:2504.00040; arXiv:2604.05030; arXiv:2504.13824)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


def _normalize_ket(psi: np.ndarray) -> np.ndarray:
    ket = np.asarray(psi, dtype=np.complex128).ravel()
    norm = float(np.linalg.norm(ket))
    if norm <= 1e-15:
        raise ValueError("State vector norm must be strictly positive.")
    return ket / norm


def _herm(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.complex128)
    return 0.5 * (arr + arr.conj().T)


def _vn_entropy_bits(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(_herm(rho))
    evals = evals[evals > 1e-14]
    return float(-np.sum(evals * np.log2(evals)))


def _trace_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(_herm(rho1 - rho2))
    return float(0.5 * np.sum(np.abs(evals)))


def _partial_trace_bipartite(rho_ab: np.ndarray, d_a: int, d_b: int, trace_out: str) -> np.ndarray:
    t = rho_ab.reshape(d_a, d_b, d_a, d_b)
    if trace_out == "A":
        return np.einsum("aiaj->ij", t)
    if trace_out == "B":
        return np.einsum("iaja->ij", t)
    raise ValueError("trace_out must be 'A' or 'B'.")


@dataclass(frozen=True, slots=True)
class ConceptualBlendResult:
    """Output of bipartite entangled conceptual blending and metaphor emergence."""

    joint_ket: np.ndarray
    schmidt_values: np.ndarray
    emerge_entropy_bits: float
    rho_blend: np.ndarray
    emergent_mass: float
    chsh_value: float


class QuantumConceptualBlender:
    """Bipartite entangled conceptual blending engine producing emergent metaphor semantics."""

    def __init__(
        self,
        dim: int,
        bridges: Sequence[tuple[float, np.ndarray, np.ndarray]],
        fusion_unitary: np.ndarray,
        swap_coupling: float = 0.25,
    ) -> None:
        self.dim = int(dim)
        h_blend = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
        for lam, g_a, g_b in bridges:
            h_blend += float(lam) * np.kron(_herm(g_a), _herm(g_b))
        idx = np.arange(dim * dim)
        swap_idx = (idx % dim) * dim + (idx // dim)
        h_swap = np.eye(dim * dim, dtype=np.complex128)[swap_idx]
        self.h_blend = _herm(h_blend + float(swap_coupling) * h_swap)

        w = np.asarray(fusion_unitary, dtype=np.complex128)
        if not np.allclose(w.conj().T @ w, np.eye(dim * dim), atol=1e-8):
            raise ValueError("fusion_unitary must be unitary in U(d^2).")
        self.kraus_ops = [w[a * dim : (a + 1) * dim, :] for a in range(dim)]

    def blend(
        self,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
        *,
        tau: float = 1.0,
        chsh_ops: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> ConceptualBlendResult:
        ka, kb = _normalize_ket(psi_a), _normalize_ket(psi_b)
        u_blend = expm(-1j * float(tau) * self.h_blend)
        psi_ab = u_blend @ np.kron(ka, kb)
        schmidt = np.linalg.svd(psi_ab.reshape(self.dim, self.dim), compute_uv=False)
        probs = schmidt[schmidt > 1e-14] ** 2
        s_emerge = float(-np.sum(probs * np.log2(probs)))

        rho_blend = _herm(sum(np.outer(K @ psi_ab, (K @ psi_ab).conj()) for K in self.kraus_ops))
        rho_blend /= float(np.real(np.trace(rho_blend)))

        q_lit, _ = np.linalg.qr(np.column_stack([ka, kb]), mode="reduced")
        pi_perp = np.eye(self.dim, dtype=np.complex128) - q_lit @ q_lit.conj().T
        emergent_mass = float(np.clip(np.real(np.trace(pi_perp @ rho_blend)), 0.0, 1.0))

        chsh_val = 0.0
        if chsh_ops is not None:
            a0, a1, b0, b1 = chsh_ops
            bell_op = np.kron(a0, b0 + b1) + np.kron(a1, b0 - b1)
            chsh_val = float(np.abs(np.vdot(psi_ab, bell_op @ psi_ab)))

        return ConceptualBlendResult(
            joint_ket=psi_ab,
            schmidt_values=schmidt,
            emerge_entropy_bits=s_emerge,
            rho_blend=rho_blend,
            emergent_mass=emergent_mass,
            chsh_value=chsh_val,
        )


@dataclass(frozen=True, slots=True)
class PragmaticCombResult:
    """Diagnostics for non-Markovian pragmatic implicature and irony inversion."""

    response_matrix: np.ndarray
    singular_values: np.ndarray
    non_markovianity: float
    irony_trace_distance: float


class NonMarkovianPragmaticComb:
    """Multi-time quantum comb modeling non-Markovian conversational context and irony shifts."""

    def __init__(
        self,
        d_s: int,
        d_e: int,
        h_s: np.ndarray,
        h_e: np.ndarray,
        couplings: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        g_prag: float = 1.0,
        dt: float = 1.0,
    ) -> None:
        self.d_s, self.d_e = int(d_s), int(d_e)
        h_tot = np.kron(_herm(h_s), np.eye(d_e)) + np.kron(np.eye(d_s), _herm(h_e))
        for l_s, r_e in couplings:
            h_tot += float(g_prag) * np.kron(_herm(l_s), _herm(r_e))
        self.u_se = expm(-1j * float(dt) * _herm(h_tot))

    def step(self, rho_se: np.ndarray, utterance_kraus: Sequence[np.ndarray]) -> np.ndarray:
        id_e = np.eye(self.d_e, dtype=np.complex128)
        intervened = sum(
            np.kron(K, id_e) @ rho_se @ np.kron(K.conj().T, id_e) for K in utterance_kraus
        )
        out = _herm(self.u_se @ intervened @ self.u_se.conj().T)
        return out / float(np.real(np.trace(out)))

    def causal_break_probe(
        self,
        rho_se_init: np.ndarray,
        histories: Sequence[Sequence[Sequence[np.ndarray]]],
        literal_ket: np.ndarray,
        povm_effects: Sequence[np.ndarray],
    ) -> PragmaticCombResult:
        sigma_lit = np.outer(_normalize_ket(literal_ket), _normalize_ket(literal_ket).conj())
        post_states: list[np.ndarray] = []
        v_mat = np.zeros((len(povm_effects), len(histories)), dtype=np.float64)

        for h_idx, hist in enumerate(histories):
            rho_se = rho_se_init.copy()
            for utt_kraus in hist:
                rho_se = self.step(rho_se, utt_kraus)
            rho_e = _partial_trace_bipartite(rho_se, self.d_s, self.d_e, trace_out="A")
            rho_post_se = _herm(self.u_se @ np.kron(sigma_lit, rho_e) @ self.u_se.conj().T)
            rho_post_s = _herm(
                _partial_trace_bipartite(rho_post_se, self.d_s, self.d_e, trace_out="B")
            )
            rho_post_s /= float(np.real(np.trace(rho_post_s)))
            post_states.append(rho_post_s)
            for f_idx, eff in enumerate(povm_effects):
                v_mat[f_idx, h_idx] = float(np.real(np.trace(eff @ rho_post_s)))

        svals = np.linalg.svd(v_mat, compute_uv=False)
        nm_score = float(1.0 - (svals[0] ** 2) / max(float(np.sum(svals**2)), 1e-15))
        irony_dist = (
            _trace_distance(post_states[0], post_states[1]) if len(post_states) >= 2 else 0.0
        )
        return PragmaticCombResult(
            response_matrix=v_mat,
            singular_values=svals,
            non_markovianity=nm_score,
            irony_trace_distance=irony_dist,
        )


@dataclass(frozen=True, slots=True)
class ScopeParseResult:
    """Output of softmax-free non-commuting quantifier/syntactic scope superposition parsing."""

    commutator_norm: float
    prob_order_ab: float
    prob_order_ba: float
    interference_term: float
    ambiguity_entropy_bits: float
    rho_sem: np.ndarray


class NonCommutingScopeParser:
    """Models quantifier/structural ambiguity via non-commuting projector phase reflections."""

    def __init__(
        self,
        proj_a: np.ndarray,
        proj_b: np.ndarray,
        *,
        phi_a: float = np.pi,
        phi_b: float = np.pi / 2.0,
    ) -> None:
        self.p_a, self.p_b = _herm(proj_a), _herm(proj_b)
        self.dim = int(self.p_a.shape[0])
        for p in (self.p_a, self.p_b):
            if not np.allclose(p @ p, p, atol=1e-8):
                raise ValueError("Scope operators must be idempotent orthogonal projectors.")
        eye = np.eye(self.dim, dtype=np.complex128)
        r_a = eye - (1.0 - np.exp(1j * phi_a)) * self.p_a
        r_b = eye - (1.0 - np.exp(1j * phi_b)) * self.p_b
        self.u_ab = r_b @ r_a
        self.u_ba = r_a @ r_b
        self.commutator_norm = float(
            np.linalg.norm(self.u_ab @ self.u_ba - self.u_ba @ self.u_ab, "fro")
        )

    def parse(
        self,
        sent_ket: np.ndarray,
        ctx_proj: np.ndarray,
        *,
        control_amplitudes: tuple[complex, complex] = (1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)),
    ) -> ScopeParseResult:
        psi0 = _normalize_ket(sent_ket)
        alpha = _normalize_ket(np.array(control_amplitudes, dtype=np.complex128))
        pi_ctx = _herm(ctx_proj)

        psi_ab = self.u_ab @ psi0
        psi_ba = self.u_ba @ psi0
        rho_sem = _herm(
            (abs(alpha[0]) ** 2) * np.outer(psi_ab, psi_ab.conj())
            + (abs(alpha[1]) ** 2) * np.outer(psi_ba, psi_ba.conj())
        )
        rho_sem /= float(np.real(np.trace(rho_sem)))

        w0 = float(
            (abs(alpha[0]) ** 2) * max(0.0, float(np.real(np.vdot(psi_ab, pi_ctx @ psi_ab))))
        )
        w1 = float(
            (abs(alpha[1]) ** 2) * max(0.0, float(np.real(np.vdot(psi_ba, pi_ctx @ psi_ba))))
        )
        total = max(w0 + w1, 1e-15)
        interf = float(np.real(np.conj(alpha[0]) * alpha[1] * np.vdot(psi_ab, pi_ctx @ psi_ba)))

        return ScopeParseResult(
            commutator_norm=self.commutator_norm,
            prob_order_ab=w0 / total,
            prob_order_ba=w1 / total,
            interference_term=interf,
            ambiguity_entropy_bits=_vn_entropy_bits(rho_sem),
            rho_sem=rho_sem,
        )


__all__ = [
    "ConceptualBlendResult",
    "NonCommutingScopeParser",
    "NonMarkovianPragmaticComb",
    "PragmaticCombResult",
    "QuantumConceptualBlender",
    "ScopeParseResult",
]
