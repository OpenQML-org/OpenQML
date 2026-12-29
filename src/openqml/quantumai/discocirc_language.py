"""All-Quantum Language & Discourse Understanding: DisCoCirc & Context-POVM Lexical Disambiguation.

Implements methods in non-autoregressive all-quantum NLP:
- DisCoCirc multi-sentence compositional discourse circuits: entity noun wires, local unitary/CPTP
  modifier & transitive-verb entangling gates, and mixed-process coreference binding
  (lambeq Gen II, arXiv:2505.13208; Quantum Ambiguity, arXiv:2504.00040; arXiv:2507.02940;
  arXiv:2511.08601; Quantum State Tracking, arXiv:2608.11066; Mu-DisCoCat, arXiv:2610.08131)
- Density-matrix lexical polysemy superposition & selective Luders context-POVM disambiguation
  supporting multilingual (Chinese-English) cross-lingual semantic alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.linalg import eigvalsh, sqrtm

from ..errors import ValidationError
from ..ir.core import integer
from .channel_program import QuantumChannelProgram, QuantumChannelStep


@dataclass(frozen=True, slots=True)
class DiscourseStepResult:
    """Output state and entanglement diagnostics of a DisCoCirc discourse composition."""

    rho_discourse: np.ndarray
    entity_qmi_bits: float
    discourse_entropy_bits: float
    trace_error: float
    min_eigenvalue: float


@dataclass(frozen=True, slots=True)
class DisambiguationResult:
    """Outcome of density-matrix lexical disambiguation under a context POVM."""

    rho_collapsed: np.ndarray
    born_probability: float
    prior_entropy_bits: float
    post_entropy_bits: float
    entropy_drop_bits: float
    purity_before: float
    purity_after: float
    target_fidelity: float


def von_neumann_entropy_bits(rho: np.ndarray, *, eps: float = 1e-15) -> float:
    """Compute von Neumann entropy S(rho) = -Tr(rho log2 rho) in bits."""
    eigs = eigvalsh(0.5 * (rho + rho.conj().T))
    eigs = eigs[eigs > eps]
    return float(-np.sum(eigs * np.log2(eigs)))


def uhlmann_fidelity_states(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Compute Uhlmann-Jozsa fidelity F(rho, sigma) in [0, 1]."""
    sr = sqrtm(0.5 * (rho + rho.conj().T))
    inner = sr @ (0.5 * (sigma + sigma.conj().T)) @ sr
    val = float(np.real(np.trace(sqrtm(0.5 * (inner + inner.conj().T)))))
    return float(np.clip(val * val, 0.0, 1.0))


def _discourse_wires(dims, targets):
    dimensions = tuple(integer(d, "wire dimension", 1) for d in dims)
    indices = tuple(integer(i, "wire index", 0) for i in targets)
    if len(set(indices)) != len(indices) or any(i >= len(dimensions) for i in indices):
        raise ValidationError("Select distinct existing discourse wires.")
    return dimensions, indices


def discourse_partial_trace(rho: np.ndarray, keep: list[int], dims: list[int]) -> np.ndarray:
    """Partial trace retaining the selected wires in the caller's order."""
    dims, keep = _discourse_wires(dims, keep)
    n = len(dims)
    trace_out = tuple(i for i in range(n) if i not in keep)
    perm = keep + trace_out + tuple(i + n for i in keep + trace_out)
    rho = np.asarray(rho)
    if rho.shape != (prod(dims),) * 2:
        raise ValidationError("Density shape does not match discourse wire dimensions.")
    t = np.transpose(rho.reshape(dims + dims), perm)
    d_keep = prod(dims[i] for i in keep)
    d_tr = prod(dims[i] for i in trace_out)
    return np.einsum("aibi->ab", t.reshape(d_keep, d_tr, d_keep, d_tr))


def apply_local_kraus(
    rho: np.ndarray,
    kraus_ops: list[np.ndarray],
    targets: list[int],
    dims: list[int],
    *,
    backend: str = "numpy",
    max_memory_mb: float | None = None,
) -> np.ndarray:
    """Apply a local CPTP channel without changing the entity wire order."""
    dims, targets = _discourse_wires(dims, targets)
    registers = {str(i): d for i, d in enumerate(dims)}
    selected = tuple(str(i) for i in targets)
    step = QuantumChannelStep(selected, {name: registers[name] for name in selected}, kraus_ops)
    program = QuantumChannelProgram(
        registers, (step,), output_order=tuple(registers), max_memory_mb=max_memory_mb
    )
    return program.evolve(rho, backend=backend)


def coreference_bind(
    rho: np.ndarray,
    pred_kraus: list[np.ndarray],
    antecedent_wires: list[int],
    weights: list[float],
    dims: list[int],
) -> np.ndarray:
    """Mixed-process DisCoCirc coreference channel routing a predicate across candidate wires."""
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0 or np.any(~np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be non-empty, finite, non-negative, and sum to > 0.")
    w = w / np.sum(w)
    out = np.zeros_like(rho, dtype=np.complex128)
    for wr, wire in zip(w, antecedent_wires, strict=False):
        out += float(wr) * apply_local_kraus(rho, pred_kraus, [wire], dims)
    return 0.5 * (out + out.conj().T)


def compose_discocirc_discourse(
    entity_states: list[np.ndarray],
    operations: list[tuple[list[int], list[np.ndarray]]],
    *,
    qmi_pair: tuple[int, int] = (0, 1),
) -> DiscourseStepResult:
    """Compose a multi-entity DisCoCirc discourse state from noun states and local CPTP gates."""
    dims = [int(s.shape[0]) for s in entity_states]
    rho = np.asarray(entity_states[0], dtype=np.complex128)
    for s in entity_states[1:]:
        rho = np.kron(rho, np.asarray(s, dtype=np.complex128))
    for targets, kraus_ops in operations:
        rho = apply_local_kraus(rho, kraus_ops, targets, dims)

    if len(dims) < 2:
        qmi = 0.0
    else:
        i, j = qmi_pair
        if not (0 <= i < len(dims) and 0 <= j < len(dims)) or i == j:
            raise ValueError(
                f"qmi_pair={qmi_pair} must reference two distinct entity wires in [0, {len(dims)})."
            )
        rho_i = discourse_partial_trace(rho, [i], dims)
        rho_j = discourse_partial_trace(rho, [j], dims)
        rho_ij = discourse_partial_trace(rho, [i, j], dims)
        qmi = max(
            0.0,
            von_neumann_entropy_bits(rho_i)
            + von_neumann_entropy_bits(rho_j)
            - von_neumann_entropy_bits(rho_ij),
        )
    disc_s = von_neumann_entropy_bits(rho)
    min_eig = float(np.min(eigvalsh(0.5 * (rho + rho.conj().T))))
    tr_err = abs(float(np.real(np.trace(rho))) - 1.0)
    return DiscourseStepResult(
        rho_discourse=rho,
        entity_qmi_bits=qmi,
        discourse_entropy_bits=disc_s,
        trace_error=tr_err,
        min_eigenvalue=min_eig,
    )


def build_polysemous_state(
    probs: list[float] | np.ndarray,
    *,
    coherence: float = 0.0,
    phases: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a partially coherent density matrix encoding lexical polysemy."""
    if not np.isfinite(coherence) or not (0.0 <= coherence <= 1.0):
        raise ValueError("coherence must lie in [0.0, 1.0].")
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.all(np.isfinite(p)) or np.any(p < 0.0):
        raise ValueError("probs must be a non-empty 1D array of finite non-negative values.")
    p_sum = float(np.sum(p))
    if p_sum <= 0.0:
        raise ValueError("probs must have a strictly positive sum.")
    p = p / p_sum
    rho_mix = np.diag(p).astype(np.complex128)
    if coherence <= 0.0:
        return rho_mix
    ph = (
        np.zeros(len(p), dtype=np.float64)
        if phases is None
        else np.asarray(phases, dtype=np.float64)
    )
    psi = np.sqrt(p) * np.exp(1j * ph)
    rho = (1.0 - coherence) * rho_mix + coherence * np.outer(psi, psi.conj())
    return 0.5 * (rho + rho.conj().T)


def povm_disambiguate(
    rho: np.ndarray,
    sense_weights: list[float] | np.ndarray,
    *,
    target_sense_idx: int | None = None,
) -> DisambiguationResult:
    """Selective Luders collapse of a polysemous density matrix under context POVM E_c = diag(w)."""
    rho_c = 0.5 * (
        np.asarray(rho, dtype=np.complex128) + np.asarray(rho, dtype=np.complex128).conj().T
    )
    w = np.clip(np.asarray(sense_weights, dtype=np.float64), 0.0, 1.0)
    M_c = np.diag(np.sqrt(w)).astype(np.complex128)
    num = M_c @ rho_c @ M_c.conj().T
    prob = float(np.real(np.trace(num)))
    if prob <= 1e-15:
        raise ValueError("Context POVM has zero Born probability on the lexical state")
    rho_post = 0.5 * (num + num.conj().T) / prob

    s_prior = von_neumann_entropy_bits(rho_c)
    s_post = von_neumann_entropy_bits(rho_post)
    pur_before = float(np.real(np.trace(rho_c @ rho_c)))
    pur_after = float(np.real(np.trace(rho_post @ rho_post)))

    idx = int(np.argmax(w)) if target_sense_idx is None else int(target_sense_idx)
    sigma_target = np.zeros_like(rho_c)
    sigma_target[idx, idx] = 1.0
    fid = uhlmann_fidelity_states(rho_post, sigma_target)

    return DisambiguationResult(
        rho_collapsed=rho_post,
        born_probability=prob,
        prior_entropy_bits=s_prior,
        post_entropy_bits=s_post,
        entropy_drop_bits=s_prior - s_post,
        purity_before=pur_before,
        purity_after=pur_after,
        target_fidelity=fid,
    )


__all__ = [
    "DisambiguationResult",
    "DiscourseStepResult",
    "apply_local_kraus",
    "build_polysemous_state",
    "compose_discocirc_discourse",
    "coreference_bind",
    "discourse_partial_trace",
    "povm_disambiguate",
    "uhlmann_fidelity_states",
    "von_neumann_entropy_bits",
]
