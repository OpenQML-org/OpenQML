"""Quantum Information Bottleneck and Entanglement-Spectrum Adaptive Compression Engine.

Implements pure-NumPy + native OpenQML IR/Simulator quantum information-theoretic
analysis and adaptive compression primitives:

- ``EntanglementSpectrumReport``: bipartite Schmidt singular values, probabilities,
  Li-Haldane entanglement spectrum, von Neumann and Renyi-2 entropies, purity,
  effective Schmidt rank, and Schmidt spectral gap.
- ``QIBCompressionReport``: fidelity-adaptive bipartite Schmidt truncation telemetry,
  reconstructed unit-norm statevector, factored SVD tensors, achieved fidelity,
  discarded weight, and entropy reduction.
- ``ParetoPoint``: single operating point on the Quantum Rate-Distortion /
  Information Bottleneck Pareto frontier with bit-rate, distortion, fidelity,
  Holevo information :math:`\\chi`, and Lagrangian objectives.
- ``analyze_entanglement_spectrum``: exact bipartite Schmidt decomposition and
  entanglement-spectrum diagnostics for OpenQML circuits or statevectors.
- ``compress_state_adaptive``: Eckart-Young-optimal fidelity-adaptive Schmidt
  compression across arbitrary qubit bipartitions.
- ``QuantumInformationBottleneck``: Holevo information upper bound :math:`\\chi`,
  subsystem data-processing bound, ensemble adaptive compression, and
  Rate-Distortion Pareto frontier optimization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, Circuit
from .dense import statevector
from .density import density_matrix

__all__ = [
    "EntanglementSpectrumReport",
    "ParetoPoint",
    "QIBCompressionReport",
    "analyze_entanglement_spectrum",
    "compress_state_adaptive",
    "QuantumInformationBottleneck",
]

_DEFAULT_RANK_TOL = 1e-12
_PROB_TOL = 1e-15
_HERMITIAN_TOL = 1e-8
_HERMITIAN_TOL_SQ = _HERMITIAN_TOL * _HERMITIAN_TOL
_PSD_TOL = 1e-8
_CHOLESKY_SHIFT = 1e-10
_TRACE_TOL = 1e-6
_PRIOR_SUM_TOL = 1e-6
_PARETO_TOL = 1e-12


def _validate_log_base(log_base: Any) -> float:
    if isinstance(log_base, bool) or not isinstance(
        log_base, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"log_base must be a finite real number > 1; got {log_base!r}.")
    base = float(log_base)
    if not np.isfinite(base) or base <= 1.0:
        raise ValidationError(f"log_base must be a finite real number > 1; got {log_base!r}.")
    return base


def _validate_positive_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    out = float(value)
    if not np.isfinite(out):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    if strictly_positive and out <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {out}.")
    if min_value is not None and out < min_value:
        raise ValidationError(f"{name} must be >= {min_value}; got {out}.")
    if max_value is not None and out > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {out}.")
    return out


def _validate_positive_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer; got {value!r}.")
    out = int(value)
    if out < 1:
        raise ValidationError(f"{name} must be >= 1; got {out}.")
    if max_value is not None and out > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {out}.")
    return out


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def _to_complex_array(obj: Any, name: str) -> np.ndarray:
    if isinstance(obj, (str, bytes, Mapping)) or _contains_bool(obj):
        raise ValidationError(f"{name} must be a numeric array (not bool/str).")
    try:
        raw = np.asarray(obj)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric array.") from exc
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValidationError(f"{name} must be a numeric array; got dtype {raw.dtype}.")
    return raw.astype(np.complex128, copy=False)


def _to_real_array(obj: Any, name: str) -> np.ndarray:
    if isinstance(obj, (str, bytes, Mapping)) or _contains_bool(obj):
        raise ValidationError(f"{name} must be a real numeric array (not bool/str).")
    try:
        raw = np.asarray(obj)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a real numeric array.") from exc
    if (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValidationError(f"{name} must be a real numeric array; got dtype {raw.dtype}.")
    return raw.astype(np.float64, copy=False)


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


def _circuit_has_channels(circuit: Circuit) -> bool:
    return any(op.name in CHANNEL_GATES for op in circuit._unique_operations())


def _circuit_requires_density_matrix(circuit: Circuit) -> bool:
    return circuit.has_effects or circuit.has_runtime_control or _circuit_has_channels(circuit)


def _resolve_bipartition(
    n_qubits: int,
    cut: int | None,
    subsystem_a: Sequence[int] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if n_qubits < 2:
        raise ValidationError(
            f"Bipartite entanglement analysis requires at least 2 qubits; got {n_qubits}."
        )
    if cut is not None and subsystem_a is not None:
        raise ValidationError("Specify at most one of 'cut' or 'subsystem_a', not both.")

    if subsystem_a is not None:
        if isinstance(subsystem_a, (str, bytes, Mapping)):
            raise ValidationError("subsystem_a must be a sequence of qubit indices.")
        try:
            raw_a = list(subsystem_a)
        except TypeError as exc:
            raise ValidationError("subsystem_a must be an iterable of qubit indices.") from exc
        if len(raw_a) == 0 or len(raw_a) >= n_qubits:
            raise ValidationError(
                f"subsystem_a must be a non-empty proper subset of qubits 0..{n_qubits - 1}; "
                f"got {raw_a!r}."
            )
        seen: set[int] = set()
        sub_a: list[int] = []
        for q in raw_a:
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise ValidationError(f"Qubit index must be an integer; got {q!r}.")
            qi = int(q)
            if qi < 0 or qi >= n_qubits:
                raise ValidationError(f"Qubit index {qi} out of range for {n_qubits}-qubit system.")
            if qi in seen:
                raise ValidationError(f"Duplicate qubit index {qi} in subsystem_a.")
            seen.add(qi)
            sub_a.append(qi)
        sub_b = tuple(q for q in range(n_qubits) if q not in seen)
        return tuple(sub_a), sub_b

    resolved_cut = n_qubits // 2 if cut is None else _validate_positive_int(cut, "cut")
    if resolved_cut < 1 or resolved_cut >= n_qubits:
        raise ValidationError(f"cut must satisfy 1 <= cut <= {n_qubits - 1}; got {resolved_cut}.")
    return tuple(range(resolved_cut)), tuple(range(resolved_cut, n_qubits))


def _extract_pure_state(
    state: np.ndarray | Circuit,
    *,
    bindings: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    if isinstance(state, Circuit):
        if _circuit_requires_density_matrix(state):
            raise ValidationError(
                "Pure-state Schmidt analysis requires a unitary circuit without noise channels, "
                "non-unitary effects, or dynamic control; "
                "use QuantumInformationBottleneck for noisy/mixed-state ensembles."
            )
        vec = np.asarray(statevector(state, bindings=bindings), dtype=np.complex128)
        n_qubits = state.num_qubits
    else:
        vec = _to_complex_array(state, "state")
        if vec.ndim != 1:
            raise ValidationError(f"Pure statevector must be 1D; got array of shape {vec.shape}.")
        dim = vec.shape[0]
        if not _is_power_of_two(dim):
            raise ValidationError(f"Statevector length must be a power of 2 (>= 2); got {dim}.")
        n_qubits = int(dim.bit_length() - 1)

    if not np.all(np.isfinite(vec)):
        raise ValidationError("Statevector contains NaN or Inf values.")
    norm = float(np.linalg.norm(vec))
    if norm <= _PROB_TOL:
        raise ValidationError("Statevector has zero norm and cannot be normalized.")
    return vec / norm, n_qubits


def _prepare_hermitian_unit_trace(rho: Any) -> tuple[np.ndarray, float]:
    mat = _to_complex_array(rho, "Density matrix")
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValidationError(
            f"Density matrix must be square with dimension >= 2; got shape {mat.shape}."
        )
    if not np.all(np.isfinite(mat)):
        raise ValidationError("Density matrix contains NaN or Inf values.")
    diff = mat - mat.conj().T
    if float(np.max(diff.real * diff.real + diff.imag * diff.imag)) > _HERMITIAN_TOL_SQ:
        raise ValidationError("Density matrix must be Hermitian within numerical tolerance.")
    herm = 0.5 * (mat + mat.conj().T)
    tr = float(np.real(np.trace(herm)))
    if not np.isfinite(tr) or abs(tr - 1.0) > _TRACE_TOL:
        raise ValidationError(f"Density matrix must have unit trace; got trace {tr}.")
    return herm, tr


def _validate_density_matrix(rho: Any) -> np.ndarray:
    herm, tr = _prepare_hermitian_unit_trace(rho)
    shifted = herm.copy()
    shifted.flat[:: shifted.shape[0] + 1] += _CHOLESKY_SHIFT
    try:
        np.linalg.cholesky(shifted)
    except np.linalg.LinAlgError:
        try:
            evals = np.linalg.eigvalsh(herm)
        except np.linalg.LinAlgError as exc:
            raise ValidationError("Density matrix eigendecomposition failed.") from exc
        if float(evals[0]) < -_PSD_TOL:
            raise ValidationError(
                f"Density matrix must be positive semidefinite; minimum eigenvalue is {evals[0]:.3e}."
            )
    return herm / tr


def _validate_density_matrix_eigvals(rho: Any) -> tuple[np.ndarray, np.ndarray]:
    herm, tr = _prepare_hermitian_unit_trace(rho)
    try:
        evals = np.linalg.eigvalsh(herm)
    except np.linalg.LinAlgError as exc:
        raise ValidationError("Density matrix eigendecomposition failed.") from exc
    if float(evals[0]) < -_PSD_TOL:
        raise ValidationError(
            f"Density matrix must be positive semidefinite; minimum eigenvalue is {evals[0]:.3e}."
        )
    inv_tr = 1.0 / tr
    return herm * inv_tr, evals * inv_tr


def _validate_density_matrix_eigh(rho: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    herm, tr = _prepare_hermitian_unit_trace(rho)
    try:
        evals, evecs = np.linalg.eigh(herm)
    except np.linalg.LinAlgError as exc:
        raise ValidationError("Density matrix eigendecomposition failed.") from exc
    if float(evals[0]) < -_PSD_TOL:
        raise ValidationError(
            f"Density matrix must be positive semidefinite; minimum eigenvalue is {evals[0]:.3e}."
        )
    inv_tr = 1.0 / tr
    return herm * inv_tr, evals * inv_tr, evecs


def _extract_state_rep(
    state: np.ndarray | Circuit,
    *,
    bindings: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, bool, int]:
    """Return ``(array, is_pure, dim)`` without forming dense outer products for pure states."""
    if isinstance(state, Circuit):
        if _circuit_requires_density_matrix(state):
            dm = np.asarray(density_matrix(state, bindings=bindings), dtype=np.complex128)
            dm = _validate_density_matrix(dm)
            return dm, False, dm.shape[0]
        sv = np.asarray(statevector(state, bindings=bindings), dtype=np.complex128)
        if not np.all(np.isfinite(sv)):
            raise ValidationError("Circuit produced a non-finite statevector.")
        norm = float(np.linalg.norm(sv))
        if norm <= _PROB_TOL:
            raise ValidationError("Circuit produced a zero-norm statevector.")
        return sv / norm, True, sv.shape[0]

    arr = _to_complex_array(state, "State")
    if arr.ndim == 1:
        if arr.shape[0] < 2:
            raise ValidationError(f"Statevector must have dimension >= 2; got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Statevector contains NaN or Inf values.")
        norm = float(np.linalg.norm(arr))
        if norm <= _PROB_TOL:
            raise ValidationError("Statevector has zero norm.")
        return arr / norm, True, arr.shape[0]
    if arr.ndim == 2:
        dm = _validate_density_matrix(arr)
        return dm, False, dm.shape[0]
    raise ValidationError(
        f"State must be 1D (statevector) or 2D (density matrix); got shape {arr.shape}."
    )


def _extract_density_matrix(
    state: np.ndarray | Circuit,
    *,
    bindings: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return ``(rho, is_pure_input)`` for a Circuit, statevector, or density matrix."""
    arr, is_pure, _ = _extract_state_rep(state, bindings=bindings)
    if is_pure:
        return np.outer(arr, arr.conj()), True
    return arr, False


def _validate_priors(priors: Sequence[float] | None, count: int) -> np.ndarray:
    if count < 1:
        raise ValidationError("Ensemble must contain at least one state.")
    if priors is None:
        return np.full(count, 1.0 / count, dtype=np.float64)
    arr = _to_real_array(priors, "priors")
    if arr.ndim != 1 or arr.shape[0] != count:
        raise ValidationError(f"priors must have length {count}; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("priors contains NaN or Inf values.")
    if np.any(arr < 0.0):
        raise ValidationError("priors must be non-negative.")
    total = float(np.sum(arr))
    if total <= 0.0 or abs(total - 1.0) > _PRIOR_SUM_TOL:
        raise ValidationError(f"priors must sum to 1.0; got {total}.")
    return (arr / total).copy()


def _entropy_from_probabilities(probs: np.ndarray, log_base: float) -> tuple[float, float, float]:
    """Compute ``(von_neumann_entropy, renyi2_entropy, purity)`` from probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 0.0, 1.0)
    total = float(np.sum(p))
    if total <= 0.0:
        raise ValidationError("Probability spectrum has zero total weight.")
    p = p / total
    inv_log_base = 1.0 / float(np.log(log_base))

    active = p[p > _PROB_TOL]
    vn = float(-np.sum(active * np.log(active)) * inv_log_base)
    vn = max(0.0, vn)

    purity = float(np.sum(p * p))
    purity = float(np.clip(purity, 1.0 / max(1, p.size), 1.0))
    renyi2 = float(-np.log(purity) * inv_log_base)
    renyi2 = max(0.0, renyi2)
    return vn, renyi2, purity


def _reshape_bipartite(
    vec: np.ndarray,
    n_qubits: int,
    subsystem_a: tuple[int, ...],
    subsystem_b: tuple[int, ...],
) -> np.ndarray:
    order = subsystem_a + subsystem_b
    dim_a = 1 << len(subsystem_a)
    dim_b = 1 << len(subsystem_b)
    if order == tuple(range(n_qubits)):
        return vec.reshape((dim_a, dim_b))
    tensor = vec.reshape((2,) * n_qubits)
    return np.transpose(tensor, axes=order).reshape((dim_a, dim_b))


def _bipartite_svd_values(
    vec: np.ndarray,
    n_qubits: int,
    subsystem_a: tuple[int, ...],
    subsystem_b: tuple[int, ...],
) -> np.ndarray:
    dim_a = 1 << len(subsystem_a)
    dim_b = 1 << len(subsystem_b)
    identity = tuple(range(n_qubits))
    if subsystem_a + subsystem_b == identity:
        matrix = vec.reshape((dim_a, dim_b))
    elif subsystem_b + subsystem_a == identity:
        matrix = vec.reshape((dim_b, dim_a))
    else:
        tensor = vec.reshape((2,) * n_qubits)
        matrix = np.transpose(tensor, axes=subsystem_a + subsystem_b).reshape((dim_a, dim_b))
    s = np.linalg.svd(matrix, compute_uv=False)
    s_norm = float(np.linalg.norm(s))
    if s_norm > 0.0:
        s = s / s_norm
    return s.astype(np.float64, copy=False)


def _bipartite_svd(
    vec: np.ndarray,
    n_qubits: int,
    subsystem_a: tuple[int, ...],
    subsystem_b: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = _reshape_bipartite(vec, n_qubits, subsystem_a, subsystem_b)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    s_norm = float(np.linalg.norm(s))
    if s_norm > 0.0:
        s = s / s_norm
    return u, s.astype(np.float64, copy=False), vh


def _reconstruct_from_bipartite_svd(
    u_k: np.ndarray,
    s_k: np.ndarray,
    vh_k: np.ndarray,
    n_qubits: int,
    subsystem_a: tuple[int, ...],
    subsystem_b: tuple[int, ...],
) -> np.ndarray:
    order = subsystem_a + subsystem_b
    matrix_k = (u_k * s_k[np.newaxis, :]) @ vh_k
    if order == tuple(range(n_qubits)):
        vec = matrix_k.reshape((1 << n_qubits,)).astype(np.complex128, copy=False)
    else:
        inv_order = tuple(np.argsort(order).tolist())
        tensor_perm = matrix_k.reshape((2,) * n_qubits)
        vec = (
            np.transpose(tensor_perm, axes=inv_order)
            .reshape((1 << n_qubits,))
            .astype(np.complex128, copy=False)
        )
    norm = float(np.linalg.norm(vec))
    if norm <= _PROB_TOL:
        raise ValidationError("Reconstructed state has zero norm.")
    return vec / norm


def _partial_trace_validated(
    mat: np.ndarray,
    n_qubits: int,
    sub_a: tuple[int, ...],
    sub_b: tuple[int, ...],
) -> np.ndarray:
    dim_a = 1 << len(sub_a)
    dim_b = 1 << len(sub_b)
    identity = tuple(range(n_qubits))
    if sub_a + sub_b == identity:
        view = mat.reshape((dim_a, dim_b, dim_a, dim_b))
        reduced = np.einsum("ibjb->ij", view)
    elif sub_b + sub_a == identity:
        view = mat.reshape((dim_b, dim_a, dim_b, dim_a))
        reduced = np.einsum("bibj->ij", view)
    else:
        order = sub_a + sub_b
        tensor = mat.reshape((2,) * (2 * n_qubits))
        axes = order + tuple(q + n_qubits for q in order)
        permuted = np.transpose(tensor, axes=axes).reshape((dim_a, dim_b, dim_a, dim_b))
        reduced = np.einsum("ibjb->ij", permuted)
    reduced = 0.5 * (reduced + reduced.conj().T)
    tr = float(np.real(np.trace(reduced)))
    return reduced / tr if tr > _PROB_TOL else reduced


def _pure_partial_trace(
    vec: np.ndarray,
    n_qubits: int,
    sub_a: tuple[int, ...],
    sub_b: tuple[int, ...],
) -> np.ndarray:
    dim_a = 1 << len(sub_a)
    dim_b = 1 << len(sub_b)
    identity = tuple(range(n_qubits))
    if sub_a + sub_b == identity:
        mat = vec.reshape((dim_a, dim_b))
        reduced = mat @ mat.conj().T
    elif sub_b + sub_a == identity:
        mat = vec.reshape((dim_b, dim_a))
        reduced = mat.T @ mat.conj()
    else:
        mat = _reshape_bipartite(vec, n_qubits, sub_a, sub_b)
        reduced = mat @ mat.conj().T
    reduced = 0.5 * (reduced + reduced.conj().T)
    tr = float(np.real(np.trace(reduced)))
    return reduced / tr if tr > _PROB_TOL else reduced


def _pure_ensemble_holevo(
    pure_vecs: Sequence[np.ndarray],
    probs: np.ndarray,
    log_base: float,
) -> float:
    active_vecs = [vec for p_x, vec in zip(probs, pure_vecs, strict=False) if p_x > 0.0]
    active_p = probs[probs > 0.0]
    m = len(active_vecs)
    if m <= 1:
        return 0.0
    dim = active_vecs[0].shape[0]
    weighted = np.empty((m, dim), dtype=np.complex128)
    sqrt_p = np.sqrt(active_p)
    for idx, (sp, vec) in enumerate(zip(sqrt_p, active_vecs, strict=False)):
        weighted[idx] = sp * vec
    gram = weighted @ weighted.conj().T if m <= dim else weighted.conj().T @ weighted
    gram = 0.5 * (gram + gram.conj().T)
    evals = np.linalg.eigvalsh(gram)
    vn, _, _ = _entropy_from_probabilities(np.clip(evals, 0.0, None), log_base)
    return max(0.0, float(vn))


def _build_spectrum_report(
    n_qubits: int,
    subsystem_a: tuple[int, ...],
    subsystem_b: tuple[int, ...],
    schmidt_values: np.ndarray,
    *,
    log_base: float,
    rank_tol: float,
) -> EntanglementSpectrumReport:
    s = np.asarray(schmidt_values, dtype=np.float64)
    probs = s * s
    prob_sum = float(np.sum(probs))
    if prob_sum > 0.0:
        probs = probs / prob_sum
        s = np.sqrt(probs)

    active_mask = probs > rank_tol
    if not np.any(active_mask):
        active_mask[0] = True
    active_probs = probs[active_mask]
    schmidt_rank = int(np.sum(active_mask))
    entanglement_spectrum = -np.log(active_probs)
    entanglement_spectrum = np.maximum(0.0, entanglement_spectrum)

    vn, renyi2, purity = _entropy_from_probabilities(probs, log_base)
    effective_rank = float(1.0 / purity)
    max_rank = min(1 << len(subsystem_a), 1 << len(subsystem_b))
    max_entropy = float(np.log(max_rank) / np.log(log_base)) if max_rank > 1 else 0.0
    normalized_entropy = float(vn / max_entropy) if max_entropy > 0.0 else 0.0
    spectral_gap = float(probs[0] - probs[1]) if probs.size >= 2 else float(probs[0])

    return EntanglementSpectrumReport(
        n_qubits=n_qubits,
        subsystem_a=subsystem_a,
        subsystem_b=subsystem_b,
        schmidt_values=s.copy(),
        schmidt_probabilities=probs.copy(),
        entanglement_spectrum=entanglement_spectrum.copy(),
        schmidt_rank=schmidt_rank,
        effective_rank=effective_rank,
        von_neumann_entropy=vn,
        renyi2_entropy=renyi2,
        purity=purity,
        max_entropy=max_entropy,
        normalized_entropy=normalized_entropy,
        spectral_gap=spectral_gap,
        log_base=log_base,
    )


@dataclass(frozen=True)
class EntanglementSpectrumReport:
    """Bipartite Schmidt decomposition and entanglement spectrum diagnostics."""

    n_qubits: int
    subsystem_a: tuple[int, ...]
    subsystem_b: tuple[int, ...]
    schmidt_values: np.ndarray
    schmidt_probabilities: np.ndarray
    entanglement_spectrum: np.ndarray
    schmidt_rank: int
    effective_rank: float
    von_neumann_entropy: float
    renyi2_entropy: float
    purity: float
    max_entropy: float
    normalized_entropy: float
    spectral_gap: float
    log_base: float = 2.0


@dataclass(frozen=True)
class QIBCompressionReport:
    """Telemetry and reconstructed state from fidelity-adaptive Schmidt compression."""

    original_spectrum: EntanglementSpectrumReport
    compressed_spectrum: EntanglementSpectrumReport
    compressed_state: np.ndarray
    kept_rank: int
    original_rank: int
    max_possible_rank: int
    target_fidelity: float
    achieved_fidelity: float
    discarded_weight: float
    compression_ratio: float
    retained_rank_fraction: float
    entropy_reduction: float
    u_factors: np.ndarray
    s_factors: np.ndarray
    vh_factors: np.ndarray
    met_target: bool


@dataclass(frozen=True)
class ParetoPoint:
    """Operating point on the Quantum Rate-Distortion / Information Bottleneck frontier."""

    rank: int
    rate_bits: float
    distortion: float
    mean_fidelity: float
    holevo_chi: float
    holevo_retention: float
    mean_entanglement_entropy: float
    ib_objective: float
    rd_objective: float
    is_pareto_optimal: bool


def analyze_entanglement_spectrum(
    state: np.ndarray | Circuit,
    *,
    cut: int | None = None,
    subsystem_a: Sequence[int] | None = None,
    bindings: Mapping[str, Any] | None = None,
    log_base: float = 2.0,
    rank_tol: float = _DEFAULT_RANK_TOL,
) -> EntanglementSpectrumReport:
    """Analyze the bipartite Schmidt decomposition and entanglement spectrum of a pure state.

    Parameters
    ----------
    state:
        An OpenQML ``Circuit`` (unitary) or a 1D complex statevector of length ``2**n``.
    cut:
        Integer split index ``1 <= cut <= n - 1`` defining ``subsystem_a = (0, ..., cut - 1)``.
        Defaults to ``n // 2`` when both ``cut`` and ``subsystem_a`` are ``None``.
    subsystem_a:
        Explicit non-empty proper subset of qubit indices forming subsystem ``A``.
    bindings:
        Optional parameter bindings if ``state`` is a parameterized OpenQML ``Circuit``.
    log_base:
        Logarithm base for entropies (default ``2.0`` for bits; use ``np.e`` for nats).
    rank_tol:
        Threshold on Schmidt probabilities ``lambda_i`` for numerical Schmidt rank.
    """
    base = _validate_log_base(log_base)
    tol = _validate_positive_float(rank_tol, "rank_tol", strictly_positive=True)
    vec, n_qubits = _extract_pure_state(state, bindings=bindings)
    sub_a, sub_b = _resolve_bipartition(n_qubits, cut, subsystem_a)
    s = _bipartite_svd_values(vec, n_qubits, sub_a, sub_b)
    return _build_spectrum_report(n_qubits, sub_a, sub_b, s, log_base=base, rank_tol=tol)


def compress_state_adaptive(
    state: np.ndarray | Circuit,
    *,
    target_fidelity: float = 0.99,
    cut: int | None = None,
    subsystem_a: Sequence[int] | None = None,
    max_rank: int | None = None,
    min_rank: int = 1,
    bindings: Mapping[str, Any] | None = None,
    log_base: float = 2.0,
    rank_tol: float = _DEFAULT_RANK_TOL,
) -> QIBCompressionReport:
    """Compress a pure quantum state via Eckart-Young fidelity-adaptive Schmidt truncation.

    Truncates the bipartite Schmidt spectrum to the smallest rank ``k >= min_rank``
    whose cumulative Schmidt weight :math:`W_k = \\sum_{i < k} \\lambda_i` satisfies
    :math:`W_k \\ge \\text{target\\_fidelity}` (subject to ``max_rank`` if provided),
    then renormalizes the truncated state so its exact pure-state fidelity with the
    original state equals :math:`|\\langle\\psi|\\psi_k\\rangle|^2 = W_k`.
    """
    base = _validate_log_base(log_base)
    tol = _validate_positive_float(rank_tol, "rank_tol", strictly_positive=True)
    fid_target = _validate_positive_float(
        target_fidelity, "target_fidelity", min_value=0.0, max_value=1.0, strictly_positive=True
    )
    vec, n_qubits = _extract_pure_state(state, bindings=bindings)
    sub_a, sub_b = _resolve_bipartition(n_qubits, cut, subsystem_a)
    u, s, vh = _bipartite_svd(vec, n_qubits, sub_a, sub_b)

    max_possible_rank = int(s.shape[0])
    min_k = _validate_positive_int(min_rank, "min_rank", max_value=max_possible_rank)
    cap_k = (
        max_possible_rank
        if max_rank is None
        else _validate_positive_int(max_rank, "max_rank", max_value=max_possible_rank)
    )
    if min_k > cap_k:
        raise ValidationError(f"min_rank ({min_k}) cannot exceed max_rank ({cap_k}).")

    orig_report = _build_spectrum_report(n_qubits, sub_a, sub_b, s, log_base=base, rank_tol=tol)
    probs = orig_report.schmidt_probabilities
    cum_weights = np.cumsum(probs)

    # Select minimal rank k >= min_k achieving cumulative weight >= target_fidelity.
    effective_target = min(1.0, fid_target) - 1e-15
    candidates = np.nonzero(cum_weights >= effective_target)[0]
    if candidates.size > 0:
        needed_k = int(candidates[0]) + 1
    else:
        needed_k = max_possible_rank

    kept_rank = max(min_k, min(needed_k, cap_k))

    kept_weight = float(np.sum(probs[:kept_rank]))
    if kept_weight <= _PROB_TOL:
        raise ValidationError("Kept Schmidt modes have zero probability weight.")
    discarded_weight = max(0.0, 1.0 - kept_weight)

    u_k = u[:, :kept_rank].copy()
    s_k = (s[:kept_rank] / np.sqrt(kept_weight)).astype(np.float64)
    vh_k = vh[:kept_rank, :].copy()

    compressed_vec = _reconstruct_from_bipartite_svd(u_k, s_k, vh_k, n_qubits, sub_a, sub_b)
    overlap = np.vdot(vec, compressed_vec)
    achieved_fidelity = float(np.clip(np.real(overlap * np.conj(overlap)), 0.0, 1.0))

    padded_s = np.zeros(max_possible_rank, dtype=np.float64)
    padded_s[:kept_rank] = s_k
    comp_report = _build_spectrum_report(
        n_qubits, sub_a, sub_b, padded_s, log_base=base, rank_tol=tol
    )

    compression_ratio = float(max_possible_rank / kept_rank)
    retained_rank_fraction = float(kept_rank / max_possible_rank)
    entropy_reduction = float(orig_report.von_neumann_entropy - comp_report.von_neumann_entropy)
    met_target = bool(achieved_fidelity >= fid_target - 1e-12)

    return QIBCompressionReport(
        original_spectrum=orig_report,
        compressed_spectrum=comp_report,
        compressed_state=compressed_vec,
        kept_rank=kept_rank,
        original_rank=orig_report.schmidt_rank,
        max_possible_rank=max_possible_rank,
        target_fidelity=fid_target,
        achieved_fidelity=achieved_fidelity,
        discarded_weight=discarded_weight,
        compression_ratio=compression_ratio,
        retained_rank_fraction=retained_rank_fraction,
        entropy_reduction=entropy_reduction,
        u_factors=u_k,
        s_factors=s_k,
        vh_factors=vh_k,
        met_target=met_target,
    )


class QuantumInformationBottleneck:
    """Quantum Information Bottleneck analyzer for Holevo bounds and Rate-Distortion trade-offs.

    Evaluates the Holevo accessible-information upper bound

    .. math::

        \\chi(\\{(p_x, \\rho_x)\\}) = S\\!\\left(\\sum_x p_x \\rho_x\\right)
        - \\sum_x p_x S(\\rho_x),

    traces out subsystems to verify the quantum data-processing inequality, performs
    fidelity-adaptive Schmidt compression over ensembles of OpenQML circuits or states,
    and constructs the Rate-Distortion / Information Bottleneck Pareto frontier.
    """

    def __init__(
        self,
        *,
        cut: int | None = None,
        subsystem_a: Sequence[int] | None = None,
        log_base: float = 2.0,
        rank_tol: float = _DEFAULT_RANK_TOL,
    ) -> None:
        if cut is not None and subsystem_a is not None:
            raise ValidationError("Specify at most one of 'cut' or 'subsystem_a', not both.")
        if cut is not None:
            cut = _validate_positive_int(cut, "cut")
        if subsystem_a is not None:
            if isinstance(subsystem_a, (str, bytes, Mapping)):
                raise ValidationError("subsystem_a must be a sequence of qubit indices.")
            try:
                raw_a = list(subsystem_a)
            except TypeError as exc:
                raise ValidationError("subsystem_a must be an iterable of qubit indices.") from exc
            if not raw_a:
                raise ValidationError("subsystem_a must be non-empty.")
            seen_q: set[int] = set()
            validated_a: list[int] = []
            for q in raw_a:
                if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                    raise ValidationError(f"Qubit index must be an integer; got {q!r}.")
                qi = int(q)
                if qi < 0:
                    raise ValidationError(f"Qubit index must be >= 0; got {qi}.")
                if qi in seen_q:
                    raise ValidationError(f"Duplicate qubit index {qi} in subsystem_a.")
                seen_q.add(qi)
                validated_a.append(qi)
            self.subsystem_a = tuple(validated_a)
        else:
            self.subsystem_a = None
        self.cut = cut
        self.log_base = _validate_log_base(log_base)
        self.rank_tol = _validate_positive_float(rank_tol, "rank_tol", strictly_positive=True)

    @staticmethod
    def von_neumann_entropy(rho: np.ndarray, *, log_base: float = 2.0) -> float:
        """Compute the von Neumann entropy :math:`S(\\rho) = -\\mathrm{Tr}(\\rho \\log_b \\rho)`."""
        base = _validate_log_base(log_base)
        _, evals = _validate_density_matrix_eigvals(rho)
        vn, _, _ = _entropy_from_probabilities(np.clip(evals, 0.0, None), base)
        return vn

    @staticmethod
    def renyi2_entropy(rho: np.ndarray, *, log_base: float = 2.0) -> float:
        """Compute the Renyi-2 collision entropy :math:`S_2(\\rho) = -\\log_b
        \\mathrm{Tr}(\\rho^2)`.
        """
        base = _validate_log_base(log_base)
        mat = _validate_density_matrix(rho)
        purity = float(np.real(np.vdot(mat, mat)))
        purity = float(np.clip(purity, 1.0 / mat.shape[0], 1.0))
        renyi2 = float(-np.log(purity) / np.log(base))
        return max(0.0, renyi2)

    @staticmethod
    def state_fidelity(state_a: np.ndarray, state_b: np.ndarray) -> float:
        """Compute exact quantum state fidelity (pure-pure, pure-mixed, or Uhlmann mixed-mixed)."""
        arr_a = _to_complex_array(state_a, "state_a")
        arr_b = _to_complex_array(state_b, "state_b")
        if not np.all(np.isfinite(arr_a)) or not np.all(np.isfinite(arr_b)):
            raise ValidationError("States must contain only finite entries.")

        if arr_a.ndim == 1 and arr_b.ndim == 1:
            if arr_a.shape != arr_b.shape or arr_a.shape[0] < 2:
                raise ValidationError(
                    f"Statevectors must have identical 1D shape (>= 2); "
                    f"got {arr_a.shape} and {arr_b.shape}."
                )
            na = float(np.linalg.norm(arr_a))
            nb = float(np.linalg.norm(arr_b))
            if na <= _PROB_TOL or nb <= _PROB_TOL:
                raise ValidationError("Statevectors must have non-zero norm.")
            ov = np.vdot(arr_a / na, arr_b / nb)
            return float(np.clip(np.real(ov * np.conj(ov)), 0.0, 1.0))

        if arr_a.ndim == 1 and arr_b.ndim == 2:
            rho_b = _validate_density_matrix(arr_b)
            na = float(np.linalg.norm(arr_a))
            if na <= _PROB_TOL or arr_a.shape[0] < 2 or arr_a.shape[0] != rho_b.shape[0]:
                raise ValidationError("Incompatible pure state and density matrix dimensions.")
            psi = arr_a / na
            val = np.real(np.vdot(psi, rho_b @ psi))
            return float(np.clip(val, 0.0, 1.0))

        if arr_a.ndim == 2 and arr_b.ndim == 1:
            return QuantumInformationBottleneck.state_fidelity(arr_b, arr_a)

        if arr_a.ndim == 2 and arr_b.ndim == 2:
            rho, evals, evecs = _validate_density_matrix_eigh(arr_a)
            sigma = _validate_density_matrix(arr_b)
            if rho.shape != sigma.shape:
                raise ValidationError(
                    f"Density matrices must have matching shape; got {rho.shape} and {sigma.shape}."
                )
            active = evals > _PROB_TOL
            if not np.any(active):
                return 0.0
            basis = evecs[:, active] * np.sqrt(evals[active])[np.newaxis, :]
            mid = basis.conj().T @ (sigma @ basis)
            mid = 0.5 * (mid + mid.conj().T)
            mid_evals = np.linalg.eigvalsh(mid)
            root_trace = float(np.sum(np.sqrt(np.clip(mid_evals, 0.0, None))))
            return float(np.clip(root_trace * root_trace, 0.0, 1.0))

        raise ValidationError("States must be 1D statevectors or 2D density matrices.")

    @staticmethod
    def partial_trace(
        rho: np.ndarray,
        *,
        keep_qubits: Sequence[int],
    ) -> np.ndarray:
        """Trace out all qubits not in ``keep_qubits`` from a multi-qubit density matrix."""
        mat = _validate_density_matrix(rho)
        dim = mat.shape[0]
        if not _is_power_of_two(dim):
            raise ValidationError(
                f"partial_trace requires a density matrix of power-of-2 dimension; got {dim}."
            )
        n_qubits = int(dim.bit_length() - 1)
        sub_a, sub_b = _resolve_bipartition(n_qubits, None, keep_qubits)
        return _partial_trace_validated(mat, n_qubits, sub_a, sub_b)

    def _prepare_bindings(
        self,
        count: int,
        bindings_list: Sequence[Mapping[str, Any] | None] | None,
    ) -> list[Mapping[str, Any] | None]:
        if bindings_list is None:
            return [None] * count
        if isinstance(bindings_list, (str, bytes, Mapping)):
            raise ValidationError("bindings_list must be a sequence of binding mappings or None.")
        try:
            items = list(bindings_list)
        except TypeError as exc:
            raise ValidationError(
                "bindings_list must be a sequence of binding mappings or None."
            ) from exc
        if len(items) != count:
            raise ValidationError(
                f"bindings_list length ({len(items)}) must match states length ({count})."
            )
        return items

    def _holevo_from_validated_rhos(
        self,
        rhos: Sequence[np.ndarray],
        probs: np.ndarray,
    ) -> float:
        dim = rhos[0].shape[0]
        rho_avg = np.zeros((dim, dim), dtype=np.complex128)
        cond_entropy = 0.0
        for p_x, rho_x in zip(probs, rhos, strict=False):
            if p_x <= 0.0:
                continue
            rho_avg += p_x * rho_x
            evals = np.linalg.eigvalsh(rho_x)
            vn_x, _, _ = _entropy_from_probabilities(np.clip(evals, 0.0, None), self.log_base)
            cond_entropy += float(p_x) * vn_x

        rho_avg = 0.5 * (rho_avg + rho_avg.conj().T)
        avg_evals = np.linalg.eigvalsh(rho_avg)
        avg_entropy, _, _ = _entropy_from_probabilities(
            np.clip(avg_evals, 0.0, None), self.log_base
        )
        return max(0.0, float(avg_entropy - cond_entropy))

    def holevo_information(
        self,
        states: Sequence[np.ndarray | Circuit],
        priors: Sequence[float] | None = None,
        *,
        bindings_list: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> float:
        """Compute the Holevo information upper bound :math:`\\chi` of a quantum ensemble.

        For ensemble :math:`\\mathcal{E} = \\{(p_x, \\rho_x)\\}`, computes

        .. math::

            \\chi(\\mathcal{E}) = S\\!\\left(\\sum_x p_x \\rho_x\\right)
            - \\sum_x p_x S(\\rho_x) \\ge 0.
        """
        if isinstance(states, (str, bytes, Mapping)):
            raise ValidationError("states must be a non-empty sequence of states or circuits.")
        try:
            state_items = list(states)
        except TypeError as exc:
            raise ValidationError(
                "states must be a non-empty sequence of states or circuits."
            ) from exc
        if not state_items:
            raise ValidationError("states must be non-empty.")

        probs = _validate_priors(priors, len(state_items))
        bindings = self._prepare_bindings(len(state_items), bindings_list)

        reps: list[tuple[np.ndarray, bool]] = []
        dim: int | None = None
        all_pure = True
        for item, bind in zip(state_items, bindings, strict=False):
            arr, is_pure, cur_dim = _extract_state_rep(item, bindings=bind)
            if dim is None:
                dim = cur_dim
            elif cur_dim != dim:
                raise ValidationError(
                    f"All states in ensemble must share dimension {dim}; got {cur_dim}."
                )
            all_pure = all_pure and is_pure
            reps.append((arr, is_pure))

        assert dim is not None
        if all_pure:
            return _pure_ensemble_holevo([arr for arr, _ in reps], probs, self.log_base)

        rho_avg = np.zeros((dim, dim), dtype=np.complex128)
        cond_entropy = 0.0
        for p_x, (arr, is_pure) in zip(probs, reps, strict=False):
            if p_x <= 0.0:
                continue
            if is_pure:
                rho_avg += p_x * np.outer(arr, arr.conj())
            else:
                rho_avg += p_x * arr
                evals = np.linalg.eigvalsh(arr)
                vn_x, _, _ = _entropy_from_probabilities(
                    np.clip(evals, 0.0, None), self.log_base
                )
                cond_entropy += float(p_x) * vn_x

        rho_avg = 0.5 * (rho_avg + rho_avg.conj().T)
        avg_evals = np.linalg.eigvalsh(rho_avg)
        avg_entropy, _, _ = _entropy_from_probabilities(
            np.clip(avg_evals, 0.0, None), self.log_base
        )
        return max(0.0, float(avg_entropy - cond_entropy))

    def reduced_holevo_information(
        self,
        states: Sequence[np.ndarray | Circuit],
        priors: Sequence[float] | None = None,
        *,
        cut: int | None = None,
        subsystem_a: Sequence[int] | None = None,
        bindings_list: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> float:
        """Compute Holevo :math:`\\chi` after tracing out subsystem B (data-processing bound)."""
        if isinstance(states, (str, bytes, Mapping)):
            raise ValidationError("states must be a non-empty sequence of states or circuits.")
        try:
            state_items = list(states)
        except TypeError as exc:
            raise ValidationError(
                "states must be a non-empty sequence of states or circuits."
            ) from exc
        if not state_items:
            raise ValidationError("states must be non-empty.")

        probs = _validate_priors(priors, len(state_items))
        bindings = self._prepare_bindings(len(state_items), bindings_list)

        use_cut = self.cut if (cut is None and subsystem_a is None) else cut
        use_sub_a = self.subsystem_a if (cut is None and subsystem_a is None) else subsystem_a

        reduced_rhos: list[np.ndarray] = []
        expected_dim: int | None = None
        n_qubits = 0
        sub_a_resolved: tuple[int, ...] | None = None
        sub_b_resolved: tuple[int, ...] | None = None

        for item, bind in zip(state_items, bindings, strict=False):
            arr, is_pure, dim = _extract_state_rep(item, bindings=bind)
            if not _is_power_of_two(dim):
                raise ValidationError(
                    f"reduced_holevo_information requires power-of-2 dimension; got {dim}."
                )
            if expected_dim is None:
                expected_dim = dim
                n_qubits = int(dim.bit_length() - 1)
                sub_a_resolved, sub_b_resolved = _resolve_bipartition(n_qubits, use_cut, use_sub_a)
            elif dim != expected_dim:
                raise ValidationError(
                    f"All ensemble states must share dimension {expected_dim}; got {dim}."
                )
            assert sub_a_resolved is not None and sub_b_resolved is not None
            if is_pure:
                reduced_rhos.append(
                    _pure_partial_trace(arr, n_qubits, sub_a_resolved, sub_b_resolved)
                )
            else:
                reduced_rhos.append(
                    _partial_trace_validated(arr, n_qubits, sub_a_resolved, sub_b_resolved)
                )

        return self._holevo_from_validated_rhos(reduced_rhos, probs)

    def analyze_circuit(
        self,
        circuit: Circuit,
        *,
        bindings: Mapping[str, Any] | None = None,
    ) -> EntanglementSpectrumReport:
        """Evaluate an OpenQML unitary circuit and return its entanglement spectrum report."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(
                f"circuit must be an OpenQML Circuit; got {type(circuit).__name__}."
            )
        return analyze_entanglement_spectrum(
            circuit,
            cut=self.cut,
            subsystem_a=self.subsystem_a,
            bindings=bindings,
            log_base=self.log_base,
            rank_tol=self.rank_tol,
        )

    def compress_ensemble(
        self,
        states: Sequence[np.ndarray | Circuit],
        *,
        target_fidelity: float = 0.99,
        max_rank: int | None = None,
        min_rank: int = 1,
        bindings_list: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> tuple[QIBCompressionReport, ...]:
        """Adaptively compress each pure state or unitary circuit in an ensemble."""
        if isinstance(states, (str, bytes, Mapping)):
            raise ValidationError("states must be a non-empty sequence of states or circuits.")
        try:
            state_items = list(states)
        except TypeError as exc:
            raise ValidationError(
                "states must be a non-empty sequence of states or circuits."
            ) from exc
        if not state_items:
            raise ValidationError("states must be non-empty.")
        bindings = self._prepare_bindings(len(state_items), bindings_list)

        reports = [
            compress_state_adaptive(
                item,
                target_fidelity=target_fidelity,
                cut=self.cut,
                subsystem_a=self.subsystem_a,
                max_rank=max_rank,
                min_rank=min_rank,
                bindings=bind,
                log_base=self.log_base,
                rank_tol=self.rank_tol,
            )
            for item, bind in zip(state_items, bindings, strict=False)
        ]
        return tuple(reports)

    def rate_distortion_frontier(
        self,
        states: Sequence[np.ndarray | Circuit],
        priors: Sequence[float] | None = None,
        *,
        ranks: Sequence[int] | None = None,
        bindings_list: Sequence[Mapping[str, Any] | None] | None = None,
        beta: float = 1.0,
        pareto_only: bool = True,
    ) -> tuple[ParetoPoint, ...]:
        """Compute the Rate-Distortion and Holevo-Information Pareto frontier over ranks.

        For pure-state ensembles (statevectors or unitary OpenQML circuits), compresses
        each state across the configured qubit bipartition to Schmidt rank ``k``.
        For ensembles containing mixed states (density matrices or noisy circuits),
        compresses each density matrix to its top-``k`` spectral eigencomponents.
        """
        if isinstance(states, (str, bytes, Mapping)):
            raise ValidationError("states must be a non-empty sequence of states or circuits.")
        try:
            state_items = list(states)
        except TypeError as exc:
            raise ValidationError(
                "states must be a non-empty sequence of states or circuits."
            ) from exc
        if not state_items:
            raise ValidationError("states must be non-empty.")
        if not isinstance(pareto_only, bool):
            raise ValidationError(f"pareto_only must be a bool; got {type(pareto_only).__name__}.")

        beta_val = _validate_positive_float(beta, "beta", strictly_positive=True)
        probs = _validate_priors(priors, len(state_items))
        bindings = self._prepare_bindings(len(state_items), bindings_list)

        # Single-pass state extraction: avoid forming d x d matrices for pure ensembles.
        all_pure = True
        reps: list[tuple[np.ndarray, bool]] = []
        dim: int | None = None
        for item, bind in zip(state_items, bindings, strict=False):
            arr, is_pure, cur_dim = _extract_state_rep(item, bindings=bind)
            if dim is None:
                dim = cur_dim
            elif cur_dim != dim:
                raise ValidationError(
                    f"All ensemble states must share dimension {dim}; got {cur_dim}."
                )
            all_pure = all_pure and is_pure
            reps.append((arr, is_pure))

        assert dim is not None
        inv_log_base = 1.0 / float(np.log(self.log_base))
        raw_points: list[ParetoPoint] = []

        if all_pure and _is_power_of_two(dim) and dim >= 4:
            pure_vecs = [arr for arr, _ in reps]
            base_holevo = _pure_ensemble_holevo(pure_vecs, probs, self.log_base)

            n_qubits = int(dim.bit_length() - 1)
            sub_a, sub_b = _resolve_bipartition(n_qubits, self.cut, self.subsystem_a)
            max_rank = min(1 << len(sub_a), 1 << len(sub_b))
            candidate_ranks = self._resolve_candidate_ranks(ranks, max_rank)

            svds = [_bipartite_svd(vec, n_qubits, sub_a, sub_b) for vec in pure_vecs]
            schmidt_probs = [s * s for _, s, _ in svds]
            cum_weights = [np.cumsum(sp) for sp in schmidt_probs]

            active_idx = [i for i, p in enumerate(probs) if p > 0.0]
            m_act = len(active_idx)
            active_sqrt_p = np.sqrt(probs[active_idx])
            max_k = candidate_ranks[-1]

            # Precompute pairwise unnormalized overlaps <M_y^(k), M_x^(k)>_F for all k <= max_k.
            pair_overlaps: dict[tuple[int, int], np.ndarray] = {}
            for a in range(m_act):
                ix = active_idx[a]
                ux, sx, vhx = svds[ix]
                ux_m = ux[:, :max_k]
                sx_m = sx[:max_k]
                vhx_m = vhx[:max_k, :]
                for b in range(a + 1, m_act):
                    iy = active_idx[b]
                    uy, sy, vhy = svds[iy]
                    uy_m = uy[:, :max_k]
                    sy_m = sy[:max_k]
                    vhy_m = vhy[:max_k, :]
                    u_ov = uy_m.conj().T @ ux_m
                    v_ov = vhx_m @ vhy_m.conj().T
                    terms = (sy_m[:, np.newaxis] * sx_m[np.newaxis, :]) * u_ov * v_ov.T
                    prefix_2d = np.cumsum(np.cumsum(terms, axis=0), axis=1)
                    pair_overlaps[(a, b)] = np.diagonal(prefix_2d).copy()

            gram = np.empty((m_act, m_act), dtype=np.complex128)
            for k in candidate_ranks:
                mean_fid = 0.0
                mean_ent = 0.0
                inv_sqrt_w = np.empty(m_act, dtype=np.float64)
                for a, ix in enumerate(active_idx):
                    p_x = float(probs[ix])
                    w_k = float(cum_weights[ix][k - 1])
                    if w_k <= _PROB_TOL:
                        inv_sqrt_w[a] = 0.0
                        fid = 0.0
                        vn_k = 0.0
                    else:
                        inv_sqrt_w[a] = 1.0 / np.sqrt(w_k)
                        fid = float(np.clip(w_k, 0.0, 1.0))
                        vn_k, _, _ = _entropy_from_probabilities(
                            schmidt_probs[ix][:k] / w_k, self.log_base
                        )
                    mean_fid += p_x * fid
                    mean_ent += p_x * vn_k

                if m_act <= 1:
                    chi_k = 0.0
                else:
                    for a in range(m_act):
                        gram[a, a] = active_sqrt_p[a] * active_sqrt_p[a]
                        for b in range(a + 1, m_act):
                            val = (
                                active_sqrt_p[a]
                                * active_sqrt_p[b]
                                * inv_sqrt_w[a]
                                * inv_sqrt_w[b]
                                * pair_overlaps[(a, b)][k - 1]
                            )
                            gram[a, b] = val
                            gram[b, a] = np.conj(val)
                    gram_evals = np.linalg.eigvalsh(gram)
                    chi_k, _, _ = _entropy_from_probabilities(
                        np.clip(gram_evals, 0.0, None), self.log_base
                    )
                    chi_k = max(0.0, float(chi_k))

                mean_fid = float(np.clip(mean_fid, 0.0, 1.0))
                distortion = max(0.0, 1.0 - mean_fid)
                rate_bits = float(np.log(k) * inv_log_base)
                retention = float(chi_k / base_holevo) if base_holevo > _PROB_TOL else 1.0
                raw_points.append(
                    ParetoPoint(
                        rank=k,
                        rate_bits=rate_bits,
                        distortion=distortion,
                        mean_fidelity=mean_fid,
                        holevo_chi=chi_k,
                        holevo_retention=retention,
                        mean_entanglement_entropy=mean_ent,
                        ib_objective=float(rate_bits - beta_val * chi_k),
                        rd_objective=float(distortion + rate_bits / beta_val),
                        is_pareto_optimal=False,
                    )
                )
        else:
            # Mixed-state spectral truncation bottleneck over density matrix eigenmodes.
            max_rank = dim
            candidate_ranks = self._resolve_candidate_ranks(ranks, max_rank)

            active_idx = [i for i, p in enumerate(probs) if p > 0.0]
            evals_desc_list: list[np.ndarray] = []
            evecs_desc_list: list[np.ndarray] = []
            cum_weights_list: list[np.ndarray] = []

            rho_avg_base = np.zeros((dim, dim), dtype=np.complex128)
            base_cond_ent = 0.0
            for ix in active_idx:
                arr, is_pure = reps[ix]
                p_x = float(probs[ix])
                if is_pure:
                    evals_d = np.zeros(dim, dtype=np.float64)
                    evals_d[0] = 1.0
                    evecs_d = arr[:, np.newaxis]
                    rho_avg_base += p_x * np.outer(arr, arr.conj())
                else:
                    evals_asc, evecs_asc = np.linalg.eigh(arr)
                    evals_d = np.clip(evals_asc[::-1], 0.0, None)
                    evecs_d = evecs_asc[:, ::-1]
                    rho_avg_base += p_x * arr
                    vn_x, _, _ = _entropy_from_probabilities(evals_d, self.log_base)
                    base_cond_ent += p_x * vn_x
                evals_desc_list.append(evals_d)
                evecs_desc_list.append(evecs_d)
                cum_weights_list.append(np.cumsum(evals_d))

            rho_avg_base = 0.5 * (rho_avg_base + rho_avg_base.conj().T)
            base_avg_evals = np.linalg.eigvalsh(rho_avg_base)
            base_avg_ent, _, _ = _entropy_from_probabilities(
                np.clip(base_avg_evals, 0.0, None), self.log_base
            )
            base_holevo = max(0.0, float(base_avg_ent - base_cond_ent))

            unnorm_rhos = [np.zeros((dim, dim), dtype=np.complex128) for _ in active_idx]
            prev_k = 0

            for k in candidate_ranks:
                rho_avg_k = np.zeros((dim, dim), dtype=np.complex128)
                mean_fid = 0.0
                mean_ent = 0.0
                for a, ix in enumerate(active_idx):
                    p_x = float(probs[ix])
                    evals_d = evals_desc_list[a]
                    evecs_d = evecs_desc_list[a]
                    avail = evecs_d.shape[1]
                    if prev_k < avail:
                        hi = min(k, avail)
                        vecs_delta = evecs_d[:, prev_k:hi]
                        vals_delta = evals_d[prev_k:hi]
                        unnorm_rhos[a] += (vecs_delta * vals_delta[np.newaxis, :]) @ vecs_delta.conj().T

                    w_k = float(cum_weights_list[a][k - 1])
                    if w_k <= _PROB_TOL:
                        v0 = evecs_d[:, 0]
                        rho_avg_k += p_x * np.outer(v0, v0.conj())
                        fid = float(np.clip(evals_d[0], 0.0, 1.0))
                        vn_k = 0.0
                    else:
                        rho_avg_k += (p_x / w_k) * unnorm_rhos[a]
                        fid = float(np.clip(w_k, 0.0, 1.0))
                        vn_k, _, _ = _entropy_from_probabilities(
                            evals_d[:k] / w_k, self.log_base
                        )
                    mean_fid += p_x * fid
                    mean_ent += p_x * vn_k

                prev_k = k
                mean_fid = float(np.clip(mean_fid, 0.0, 1.0))
                distortion = max(0.0, 1.0 - mean_fid)
                rate_bits = float(np.log(k) * inv_log_base)

                rho_avg_k = 0.5 * (rho_avg_k + rho_avg_k.conj().T)
                avg_evals_k = np.linalg.eigvalsh(rho_avg_k)
                avg_ent_k, _, _ = _entropy_from_probabilities(
                    np.clip(avg_evals_k, 0.0, None), self.log_base
                )
                chi_k = max(0.0, float(avg_ent_k - mean_ent))
                retention = float(chi_k / base_holevo) if base_holevo > _PROB_TOL else 1.0
                raw_points.append(
                    ParetoPoint(
                        rank=k,
                        rate_bits=rate_bits,
                        distortion=distortion,
                        mean_fidelity=mean_fid,
                        holevo_chi=chi_k,
                        holevo_retention=retention,
                        mean_entanglement_entropy=mean_ent,
                        ib_objective=float(rate_bits - beta_val * chi_k),
                        rd_objective=float(distortion + rate_bits / beta_val),
                        is_pareto_optimal=False,
                    )
                )

        # Sort by ascending rate_bits (and rank) and identify Pareto-optimal frontier in (rate,
        # distortion).
        raw_points.sort(key=lambda pt: (pt.rate_bits, pt.rank))
        marked: list[ParetoPoint] = []
        best_distortion = float("inf")
        for pt in raw_points:
            # Since points are sorted by strictly increasing rate_bits, a point is
            # Pareto-optimal iff it strictly improves distortion over all lower-rate points.
            is_opt = pt.distortion < best_distortion - _PARETO_TOL
            if is_opt:
                best_distortion = pt.distortion
            updated = ParetoPoint(
                rank=pt.rank,
                rate_bits=pt.rate_bits,
                distortion=pt.distortion,
                mean_fidelity=pt.mean_fidelity,
                holevo_chi=pt.holevo_chi,
                holevo_retention=pt.holevo_retention,
                mean_entanglement_entropy=pt.mean_entanglement_entropy,
                ib_objective=pt.ib_objective,
                rd_objective=pt.rd_objective,
                is_pareto_optimal=is_opt,
            )
            if not pareto_only or is_opt:
                marked.append(updated)

        return tuple(marked)

    def _resolve_candidate_ranks(
        self,
        ranks: Sequence[int] | None,
        max_rank: int,
    ) -> list[int]:
        if ranks is None:
            return list(range(1, max_rank + 1))
        if isinstance(ranks, (str, bytes, Mapping)):
            raise ValidationError("ranks must be a non-empty sequence of positive integers.")
        try:
            items = list(ranks)
        except TypeError as exc:
            raise ValidationError(
                "ranks must be a non-empty sequence of positive integers."
            ) from exc
        if not items:
            raise ValidationError("ranks must be non-empty.")
        validated = sorted({_validate_positive_int(r, "rank", max_value=max_rank) for r in items})
        return validated

    def select_operating_point(
        self,
        frontier: Sequence[ParetoPoint],
        *,
        beta: float | None = None,
        max_distortion: float | None = None,
        min_fidelity: float | None = None,
        min_holevo_retention: float | None = None,
        objective: str = "rd",
    ) -> ParetoPoint:
        """Select the optimal operating point on a Rate-Distortion Pareto frontier.

        When constraints (``max_distortion``, ``min_fidelity``, ``min_holevo_retention``)
        are given, filters feasible points first. Then selects either the minimum-rate
        feasible point (if ``beta is None``) or the minimizer of the chosen Lagrangian
        (``objective="rd"`` minimizes ``distortion + rate_bits / beta``;
        ``objective="ib"`` minimizes ``rate_bits - beta * holevo_chi``).
        """
        if isinstance(frontier, (str, bytes, Mapping)):
            raise ValidationError("frontier must be a non-empty sequence of ParetoPoint instances.")
        try:
            points = list(frontier)
        except TypeError as exc:
            raise ValidationError(
                "frontier must be a non-empty sequence of ParetoPoint instances."
            ) from exc
        if not points or not all(isinstance(pt, ParetoPoint) for pt in points):
            raise ValidationError("frontier must be a non-empty sequence of ParetoPoint instances.")
        if objective not in ("rd", "ib"):
            raise ValidationError(f"objective must be 'rd' or 'ib'; got {objective!r}.")

        feasible = points
        if max_distortion is not None:
            lim = _validate_positive_float(
                max_distortion, "max_distortion", min_value=0.0, max_value=1.0
            )
            feasible = [pt for pt in feasible if pt.distortion <= lim + _PARETO_TOL]
        if min_fidelity is not None:
            lim = _validate_positive_float(
                min_fidelity, "min_fidelity", min_value=0.0, max_value=1.0
            )
            feasible = [pt for pt in feasible if pt.mean_fidelity >= lim - _PARETO_TOL]
        if min_holevo_retention is not None:
            lim = _validate_positive_float(
                min_holevo_retention, "min_holevo_retention", min_value=0.0, max_value=1.0
            )
            feasible = [pt for pt in feasible if pt.holevo_retention >= lim - _PARETO_TOL]

        if not feasible:
            raise ValidationError(
                "No operating point on the Pareto frontier satisfies all specified constraints."
            )

        if beta is None:
            return min(feasible, key=lambda pt: (pt.rate_bits, pt.distortion, pt.rank))

        beta_val = _validate_positive_float(beta, "beta", strictly_positive=True)
        if objective == "ib":
            return min(
                feasible,
                key=lambda pt: (pt.rate_bits - beta_val * pt.holevo_chi, pt.rate_bits),
            )
        return min(
            feasible,
            key=lambda pt: (pt.distortion + pt.rate_bits / beta_val, pt.rate_bits),
        )
