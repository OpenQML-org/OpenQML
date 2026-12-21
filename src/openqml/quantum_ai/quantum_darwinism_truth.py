"""HQ-QID Genesis — Quantum Darwinism Epistemic Consensus & Einselected Hallucination Filter.

Implements Spectrum Broadcast Structures (SBS) and Strong Quantum Darwinism in exact O(d^3)
Gram-matrix complexity without exponential d_E^N state-vector blowup:
- Supports direct system monitoring (S -> E) and apparatus-mediated recording (S -> A -> E).
- Computes exact fragment mutual information I(S:F_m), Holevo chi(Pi_S:F_m), pointer discord D,
  SBS trace-norm bound, redundancy R_delta, functional information F_QD = log2(R_delta), and
  Touil-Yan-Zurek inter-fragment consensus c(F_a:F_b).
- Filters out both discordant/un-einselected superpositions and uncoupled zero-discord traps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _herm(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.conj().T)


def von_neumann_entropy_bits(rho: np.ndarray, eps: float = 1e-15) -> float:
    """Exact base-2 von Neumann entropy S_vN(rho) in bits."""
    evals = np.linalg.eigvalsh(_herm(rho))
    pos = evals[evals > eps]
    return float(-np.sum(pos * np.log2(pos)))


def uhlmann_fidelity_qd(rho: np.ndarray, sigma: np.ndarray, eps: float = 1e-15) -> float:
    """Exact Uhlmann fidelity F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2."""
    er, ur = np.linalg.eigh(_herm(rho))
    sr = (ur * np.sqrt(np.maximum(er, 0.0))) @ ur.conj().T
    mid = _herm(sr @ _herm(sigma) @ sr)
    em = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    return float(np.clip(np.sum(np.sqrt(em)) ** 2, 0.0, 1.0))


def build_controlled_rotations(thetas: np.ndarray, env_dim: int) -> np.ndarray:
    """Construct hypothesis-conditioned fragment unitaries V_k^(i) of shape (N, d, d_E, d_E)."""
    th = np.asarray(thetas, dtype=np.float64)
    n_frag, d = th.shape
    from ..ir.core import integer

    d_e = integer(env_dim, "env_dim", 2)
    out = np.zeros((n_frag, d, d_e, d_e), dtype=np.complex128)
    # Use distinct Pauli-Y / SU(d_E) generators per hypothesis so orthogonal angles separate cleanly
    for k in range(n_frag):
        for i in range(d):
            if d_e == 2:
                ang = 0.5 * th[k, i]
                # Rotate around distinct equatorial axes for d > 2 so hypotheses separate
                phi = (2.0 * np.pi * i / max(d, 2)) if d > 2 else 0.0
                c, s = np.cos(ang), np.sin(ang)
                out[k, i] = np.array(
                    [[c, -s * np.exp(-1j * phi)], [s * np.exp(1j * phi), c]],
                    dtype=np.complex128,
                )
            else:
                gen = np.zeros((d_e, d_e), dtype=np.complex128)
                target = (i % (d_e - 1)) + 1
                gen[0, target] = -1j
                gen[target, 0] = 1j
                evals, evecs = np.linalg.eigh(gen)
                out[k, i] = (evecs * np.exp(-0.5j * th[k, i] * evals)) @ evecs.conj().T
    return out


@dataclass(frozen=True, slots=True)
class DarwinismConfig:
    """Configuration for Spectrum Broadcast Epistemic Consensus."""

    n_fragments: int
    env_dim: int
    delta: float = 0.05
    monitoring_mode: Literal["system", "apparatus"] = "apparatus"
    lambda_discord: float = 4.0
    lambda_coherence: float = 4.0
    rejection_threshold: float = 0.35
    eps: float = 1e-12

    def __post_init__(self):
        from ..ir.core import integer

        integer(self.n_fragments, "n_fragments", 1)
        integer(self.env_dim, "env_dim", 2)


@dataclass(frozen=True, slots=True)
class PlateauProfile:
    """Exact Quantum Darwinism plateau curves across fragment sizes m = 0..N."""

    fragment_sizes: np.ndarray
    mutual_info: np.ndarray
    holevo_info: np.ndarray
    pointer_discord: np.ndarray
    sbs_residual: np.ndarray
    system_entropy: float
    pointer_entropy: float
    min_fragment_size: int | None
    redundancy: float
    functional_info: float


@dataclass(frozen=True, slots=True)
class ConsensusFilterResult:
    """Output of the Spectrum Broadcast Epistemic Consensus & Hallucination Filter."""

    filtered_rho: np.ndarray
    accepted_indices: np.ndarray
    rejected_indices: np.ndarray
    rejection_scores: np.ndarray
    orthogonality_margins: np.ndarray
    coherence_leakage: np.ndarray
    inter_fragment_consensus: float
    plateau: PlateauProfile


class SpectrumBroadcastChannel:
    """Exact O(d^3) pure-NumPy SBS broadcast channel (S -> E or S -> A -> E)."""

    def __init__(
        self,
        unitaries: np.ndarray,
        config: DarwinismConfig,
    ) -> None:
        self.unitaries = np.asarray(unitaries, dtype=np.complex128)
        self.n_frag, self.d, self.d_e, cols = self.unitaries.shape
        if self.n_frag != config.n_fragments or self.d_e != cols or self.d_e != config.env_dim:
            raise ValueError(
                "Fragment count and local dimensions must match the supplied rotations."
            )
        self.config = config
        # Pure initial observer state |0>
        self._psi0 = np.zeros(self.d_e, dtype=np.complex128)
        self._psi0[0] = 1.0
        # Precompute per-fragment overlap matrices O_k[i, j] = <0| V_k^(i)^dag V_k^(j) |0>
        # Conditional states |phi_k^(i)> = V_k^(i) |0> -> shape (N, d, d_e)
        self._cond_kets = self.unitaries[:, :, :, 0]
        # Overlaps[k, i, j] = <phi_k^(i) | phi_k^(j)>
        self._overlaps = np.einsum("kia,kja->kij", self._cond_kets.conj(), self._cond_kets)

    def decoherence_matrix(self, fragment_indices: Sequence[int]) -> np.ndarray:
        """Exact (d, d) decoherence factor matrix Gamma^(E \\ F)."""
        if self.config.monitoring_mode == "apparatus":
            return np.eye(self.d, dtype=np.complex128)
        frag_set = set(int(i) for i in fragment_indices)
        comp = [k for k in range(self.n_frag) if k not in frag_set]
        if not comp:
            return np.ones((self.d, self.d), dtype=np.complex128)
        # Gamma_{ij} = prod_{k in comp} <phi_k^(j) | phi_k^(i)> = prod O_k[j, i]
        gamma = np.prod(self._overlaps[comp], axis=0).T
        np.fill_diagonal(gamma, 1.0 + 0.0j)
        return gamma

    def fragment_gram_matrix(self, fragment_indices: Sequence[int]) -> np.ndarray:
        """Exact (d, d) Gram matrix G^(F)[i, j] = prod_{k in F} <phi_k^(i) | phi_k^(j)>."""
        if not fragment_indices:
            return np.ones((self.d, self.d), dtype=np.complex128)
        idx = list(int(i) for i in fragment_indices)
        gram = np.prod(self._overlaps[idx], axis=0)
        np.fill_diagonal(gram, 1.0 + 0.0j)
        return gram

    def sbs_distance_bound(
        self, rho_s: np.ndarray, fragment_indices: Sequence[int]
    ) -> tuple[float, float]:
        """Return (eps_dec, eps_orth) bounding 0.5 * ||rho_SF - rho_SF^SBS||_1."""
        p = np.maximum(np.real(np.diag(rho_s)), 0.0)
        gamma = self.decoherence_matrix(fragment_indices)
        gram = self.fragment_gram_matrix(fragment_indices)
        eps_dec = 0.0
        eps_orth = 0.0
        for i in range(self.d):
            for j in range(i + 1, self.d):
                eps_dec += float(abs(rho_s[i, j]) * abs(gamma[i, j]))
                eps_orth += float(np.sqrt(p[i] * p[j]) * abs(gram[i, j]))
        return eps_dec, eps_orth

    def _fragment_entropy(self, p: np.ndarray, fragment_indices: Sequence[int]) -> float:
        gram = self.fragment_gram_matrix(fragment_indices)
        sp = np.sqrt(np.maximum(p, 0.0))
        mat = (sp[:, None] * gram.T) * sp[None, :]
        return von_neumann_entropy_bits(mat)

    def fragment_metrics(
        self, rho_s: np.ndarray, fragment_indices: Sequence[int]
    ) -> tuple[float, float, float]:
        """Return exact (I(S:F), chi(Pi_S:F), D(Pi_S:F)) in bits."""
        p = np.maximum(np.real(np.diag(rho_s)), 0.0)
        gamma_all = self.decoherence_matrix([])
        gamma_comp = self.decoherence_matrix(fragment_indices)
        h_s = von_neumann_entropy_bits(rho_s * gamma_all)
        h_sf = von_neumann_entropy_bits(rho_s * gamma_comp)
        h_f = self._fragment_entropy(p, fragment_indices)
        i_sf = max(0.0, h_s + h_f - h_sf)
        # Pure conditional states -> conditional entropy = 0 -> chi(Pi_S:F) == H(F)
        chi = max(0.0, h_f)
        disc = max(0.0, i_sf - chi)
        return float(i_sf), float(chi), float(disc)

    def inter_fragment_consensus(
        self,
        rho_s: np.ndarray,
        frag_a: Sequence[int],
        frag_b: Sequence[int],
    ) -> float:
        """Compute Touil-Yan-Zurek inter-fragment consensus c(F_a:F_b) = I(F_a:F_b) / H(Pi_S)."""
        p = np.maximum(np.real(np.diag(rho_s)), 0.0)
        p_pos = p[p > 1e-15]
        h_pi = float(-np.sum(p_pos * np.log2(p_pos)))
        if h_pi <= 1e-15:
            return 1.0
        h_a = self._fragment_entropy(p, frag_a)
        h_b = self._fragment_entropy(p, frag_b)
        union = sorted(set(int(i) for i in frag_a) | set(int(i) for i in frag_b))
        h_ab = self._fragment_entropy(p, union)
        i_ab = max(0.0, h_a + h_b - h_ab)
        return float(i_ab / h_pi)

    def compute_plateau(self, rho_s: np.ndarray) -> PlateauProfile:
        """Compute exact Quantum Darwinism plateau curve across m = 0..N."""
        p = np.maximum(np.real(np.diag(rho_s)), 0.0)
        p_pos = p[p > 1e-15]
        h_pi = float(-np.sum(p_pos * np.log2(p_pos)))
        h_s = von_neumann_entropy_bits(rho_s * self.decoherence_matrix([]))

        sizes = np.arange(self.n_frag + 1, dtype=np.int64)
        mi = np.zeros(self.n_frag + 1, dtype=np.float64)
        chi_arr = np.zeros(self.n_frag + 1, dtype=np.float64)
        disc = np.zeros(self.n_frag + 1, dtype=np.float64)
        sbs_res = np.zeros(self.n_frag + 1, dtype=np.float64)

        for m in range(self.n_frag + 1):
            frag = list(range(m))
            i_v, c_v, d_v = self.fragment_metrics(rho_s, frag)
            ed, eo = self.sbs_distance_bound(rho_s, frag)
            mi[m], chi_arr[m], disc[m], sbs_res[m] = i_v, c_v, d_v, ed + eo

        thresh = (1.0 - self.config.delta) * h_pi
        m_delta: int | None = None
        for m in range(1, self.n_frag + 1):
            if chi_arr[m] >= thresh - 1e-12 and h_pi > 1e-15:
                m_delta = int(m)
                break
        if m_delta is not None:
            r_delta = float(self.n_frag / m_delta)
            f_qd = float(np.log2(r_delta))
        else:
            r_delta = 0.0
            f_qd = float("-inf")

        return PlateauProfile(
            fragment_sizes=sizes,
            mutual_info=mi,
            holevo_info=chi_arr,
            pointer_discord=disc,
            sbs_residual=sbs_res,
            system_entropy=h_s,
            pointer_entropy=h_pi,
            min_fragment_size=m_delta,
            redundancy=r_delta,
            functional_info=f_qd,
        )


class EinselectedHallucinationFilter:
    """Spectrum Broadcast Epistemic Consensus & Pointer-Basis Hallucination Filter."""

    def __init__(self, config: DarwinismConfig) -> None:
        self.config = config

    def evaluate(
        self,
        rho_s: np.ndarray,
        coupling_thetas: np.ndarray,
        probe_fragment_size: int | None = None,
    ) -> ConsensusFilterResult:
        unitaries = build_controlled_rotations(coupling_thetas, env_dim=self.config.env_dim)
        ch = SpectrumBroadcastChannel(unitaries, self.config)
        plateau = ch.compute_plateau(rho_s)

        m = max(1, ch.n_frag // 4) if probe_fragment_size is None else int(probe_fragment_size)
        frag = list(range(min(m, ch.n_frag)))
        _, chi_m, disc_m = ch.fragment_metrics(rho_s, frag)
        gram_m = ch.fragment_gram_matrix(frag)
        gamma_all = ch.decoherence_matrix([])
        p = np.maximum(np.real(np.diag(rho_s)), 0.0)
        eps = self.config.eps
        h_pi = plateau.pointer_entropy

        d_hat = max(0.0, disc_m) / (h_pi + eps)
        a_hat = min(1.0, chi_m / ((1.0 - self.config.delta) * h_pi + eps)) if h_pi > eps else 0.0

        orth_margins = np.zeros(ch.d, dtype=np.float64)
        coh_leak = np.zeros(ch.d, dtype=np.float64)
        rej_scores = np.zeros(ch.d, dtype=np.float64)
        for i in range(ch.d):
            others = [j for j in range(ch.d) if j != i]
            max_ov = max((float(abs(gram_m[i, j])) for j in others), default=0.0)
            b_i = float(np.clip(1.0 - max_ov, 0.0, 1.0))
            leak_i = float(
                sum(abs(rho_s[i, j]) * abs(gamma_all[i, j]) for j in others) / (p[i] + eps)
            )
            h_rej = 1.0 - b_i * a_hat * float(
                np.exp(-self.config.lambda_discord * d_hat - self.config.lambda_coherence * leak_i)
            )
            orth_margins[i] = b_i
            coh_leak[i] = leak_i
            rej_scores[i] = float(np.clip(h_rej, 0.0, 1.0))

        acc = np.where(rej_scores <= self.config.rejection_threshold)[0]
        rej = np.where(rej_scores > self.config.rejection_threshold)[0]
        diag_out = np.zeros(ch.d, dtype=np.float64)
        if acc.size > 0 and float(np.sum(p[acc])) > eps:
            diag_out[acc] = p[acc] / float(np.sum(p[acc]))
        filtered_rho = np.diag(diag_out).astype(np.complex128)

        half = max(1, ch.n_frag // 2)
        consensus = ch.inter_fragment_consensus(
            rho_s, list(range(half)), list(range(half, ch.n_frag))
        )
        return ConsensusFilterResult(
            filtered_rho=filtered_rho,
            accepted_indices=acc,
            rejected_indices=rej,
            rejection_scores=rej_scores,
            orthogonality_margins=orth_margins,
            coherence_leakage=coh_leak,
            inter_fragment_consensus=consensus,
            plateau=plateau,
        )


__all__ = [
    "DarwinismConfig",
    "PlateauProfile",
    "ConsensusFilterResult",
    "SpectrumBroadcastChannel",
    "EinselectedHallucinationFilter",
    "build_controlled_rotations",
    "von_neumann_entropy_bits",
    "uhlmann_fidelity_qd",
]
