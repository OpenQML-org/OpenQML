"""Self-healing adaptive quantum circuit compiler for barren plateau mitigation.

Pure NumPy + native OpenQML IR / Autodiff / Statevector implementation.
Provides online trainability diagnosis (local gradient variance, entangling
gate density, empirical QFIM effective rank, and composite barren-plateau risk)
and two surgical healing passes:
  1. ``lightcone_prune``: strictly semantics-preserving backward causal
     lightcone pruning (expectation error < 1e-11).
  2. ``identity_block``: function-preserving identity-block surgical
     restructuring (calibrated shallow core + V(alpha) V^dagger(beta) blocks
     initialized at beta = alpha) to restore local gradient variance.
  3. ``auto``: adaptive combination guided by online diagnosis.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._random import resolve_seed
from ..autodiff.adjoint import (
    _NUMPY_OPS,
    AdjointPlan,
    _costate_fast,
    _derivative_matrix,
    _forward,
    _reverse,
)
from ..autodiff.geometry import QuantumMetricPlan
from ..compute.kernel import memory_budget
from ..errors import ValidationError, _require_choice
from ..sim.dense import (
    _FIXED,
    _apply_numpy,
    _expectations_from_state,
    _numpy_gate_matrix,
)
from ..sim.dense import expectation as dense_expectation
from .core import (
    _ZERO_PHASE,
    Circuit,
    OperationBuffer,
    _fast_expression,
    _fast_op,
    _require_circuit,
    _spawn_circuit,
    integer,
)
from .observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from .parameters import Parameter, real

__all__ = (
    "HealingReport",
    "SelfHealingAnsatzCompiler",
    "TrainabilityDiagnosis",
)

_STRATEGIES = ("auto", "lightcone_prune", "identity_block")
_OBSERVABLE_TYPES = (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
_PAULI_AXIS = {"X": 0, "Y": 1, "Z": 2}
_LINE_SEARCH_ALPHAS = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.1], dtype=np.float64)
_FIXED_DIAG_1Q = frozenset(("z", "s", "sdg", "t", "tdg"))
_FIXED_GENERAL_1Q = frozenset(("h", "x", "y", "sx", "sxdg"))
_PAULI_MATS_2X2 = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _observable_num_qubits(observable: Any) -> int:
    if not isinstance(observable, _OBSERVABLE_TYPES):
        raise ValidationError(
            "observable must be a PauliString, Hamiltonian, SparsePauliString, or "
            f"SparseHamiltonian; got {type(observable).__name__}."
        )
    if isinstance(observable, PauliString):
        return len(observable.paulis)
    return observable.num_qubits


def _observable_support(observable: Any) -> tuple[int, ...]:
    """Return sorted qubit indices carrying non-identity Pauli support."""
    support: set[int] = set()
    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        for wire, pauli in _pauli_sites(term):
            if pauli != "I":
                support.add(int(wire))
    return tuple(sorted(support))


def _dominant_pauli_map(observable: Any) -> dict[int, str]:
    """Return the per-qubit Pauli basis of the largest-magnitude non-identity term."""
    best_term = None
    best_mag = -1.0
    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        sites = _pauli_sites(term)
        if not sites:
            continue
        mag = abs(float(term.coefficient))
        if mag > best_mag:
            best_mag = mag
            best_term = sites
    if best_term is None:
        return {}
    return {int(wire): str(pauli) for wire, pauli in best_term}


def _validate_circuit_and_observable(circuit: Circuit, observable: Any) -> int:
    _require_circuit(circuit)
    if circuit.has_effects:
        raise ValidationError(
            "SelfHealingAnsatzCompiler requires a unitary pure-state circuit without "
            "measurements, noise channels, or classical control."
        )
    obs_qubits = _observable_num_qubits(observable)
    if obs_qubits != circuit.num_qubits:
        raise ValidationError(
            f"Observable width ({obs_qubits}) does not match circuit width ({circuit.num_qubits})."
        )
    return circuit.num_qubits


def _normalize_params(
    circuit: Circuit,
    params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
) -> dict[str, float]:
    """Normalize parameter bindings into a validated ``{name: float}`` mapping."""
    names = circuit.parameters
    if params is None:
        if names:
            raise ValidationError(
                f"params cannot be None for a circuit with {len(names)} parameters."
            )
        return {}
    if isinstance(params, Mapping):
        missing = [name for name in names if name not in params]
        if missing:
            raise ValidationError(f"Missing parameter bindings: {missing[:5]}.")
        return {name: float(real(params[name])) for name in names}
    if isinstance(params, (str, bytes)):
        raise ValidationError(
            f"params must be a mapping or 1D sequence of real numbers; got {type(params).__name__}."
        )
    if isinstance(params, Sequence) and not isinstance(params, np.ndarray):
        if any(isinstance(v, (bool, np.bool_)) for v in params):
            raise ValidationError("Parameter values must be finite real numbers, not booleans.")
    try:
        arr = np.asarray(params)
    except Exception as exc:
        raise ValidationError("params must be a mapping or 1D numeric sequence.") from exc
    if arr.ndim != 1 or arr.shape[0] != len(names):
        raise ValidationError(f"Expected {len(names)} parameter values; got shape {arr.shape}.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValidationError("Parameter values must be finite real numbers, not booleans.")
    return {name: float(real(arr[idx])) for idx, name in enumerate(names)}


def _backward_lightcone_mask(circuit: Circuit, observable: Any) -> tuple[bool, ...]:
    """Compute exact backward causal lightcone retention mask for circuit operations.

    An operation outside the active support set ``A`` commutes with the
    Heisenberg-evolved observable ``U_after^dagger O U_after``, so removing it
    preserves ``<0|U^dagger O U|0>`` identically.
    """
    active = bytearray(circuit.num_qubits)
    for q in _observable_support(observable):
        active[q] = 1
    ops = circuit.operations
    n_ops = len(ops)
    keep = [False] * n_ops
    for idx in range(n_ops - 1, -1, -1):
        op = ops[idx]
        name = op.name
        if name == "barrier" or name == "id":
            continue
        qs = op.qubits
        nq = len(qs)
        if nq == 1:
            if active[qs[0]]:
                keep[idx] = True
        elif nq == 2:
            q0, q1 = qs
            if active[q0] or active[q1]:
                keep[idx] = True
                active[q0] = 1
                active[q1] = 1
        else:
            for q in qs:
                if active[q]:
                    keep[idx] = True
                    for q2 in qs:
                        active[q2] = 1
                    break
    return tuple(keep)


def _prune_lightcone_circuit(
    circuit: Circuit,
    observable: Any,
    *,
    mask: tuple[bool, ...] | None = None,
) -> tuple[Circuit, int]:
    """Return a semantically equivalent circuit pruned to the backward causal lightcone."""
    if mask is None:
        mask = _backward_lightcone_mask(circuit, observable)
    ops = circuit.operations
    kept_ops = tuple(op for op, keep in zip(ops, mask, strict=True) if keep)
    total_quantum_ops = sum(1 for op in ops if op.name != "barrier")
    pruned_count = total_quantum_ops - len(kept_ops)
    pruned = circuit._spawn(OperationBuffer.from_tuple(kept_ops), global_phase=_ZERO_PHASE)
    return pruned, pruned_count


def _compact_circuit_and_observable(
    circuit: Circuit,
    observable: Any,
    *,
    mask: tuple[bool, ...] | None = None,
) -> tuple[Circuit | None, Any, float]:
    """Compress a circuit and observable onto the active lightcone qubits.

    Returns ``(compact_circuit, compact_observable, const_expectation)``.
    When the observable has empty Pauli support, ``compact_circuit`` is ``None``
    and ``const_expectation`` holds the exact scalar expectation value.
    """
    ops = circuit.operations
    if mask is None:
        kept_ops = [op for op in ops if op.name != "barrier" and op.name != "id"]
    else:
        kept_ops = [op for op, keep in zip(ops, mask, strict=True) if keep]

    used: set[int] = set(_observable_support(observable))
    for op in kept_ops:
        used.update(op.qubits)

    if not used:
        const_val = sum(float(term.coefficient) for term in _pauli_terms(observable))
        return None, observable, const_val

    m = len(used)
    if m == circuit.num_qubits:
        if len(kept_ops) == len(ops):
            return circuit, observable, 0.0
        pruned = circuit._spawn(
            OperationBuffer.from_tuple(tuple(kept_ops)), global_phase=_ZERO_PHASE
        )
        return pruned, observable, 0.0

    sorted_qubits = tuple(sorted(used))
    qmap = {q: i for i, q in enumerate(sorted_qubits)}
    remapped_ops = tuple(
        _fast_op(
            op.name,
            tuple(qmap[q] for q in op.qubits),
            op.params,
            op.clbits,
            op.matrix,
            op.kraus,
            op.condition,
            op.blocks,
        )
        for op in kept_ops
    )
    compact_circuit = _spawn_circuit(m, OperationBuffer.from_tuple(remapped_ops), 0, _ZERO_PHASE)

    compact_terms: list[PauliString] = []
    for term in _pauli_terms(observable):
        coeff = float(term.coefficient)
        if coeff == 0.0:
            continue
        sites = _pauli_sites(term)
        if not sites:
            compact_terms.append(PauliString("I" * m, coeff))
        else:
            chars = ["I"] * m
            for wire, pauli in sites:
                chars[qmap[int(wire)]] = pauli
            compact_terms.append(PauliString("".join(chars), coeff))

    if not compact_terms:
        compact_obs: Any = PauliString("I" * m, 0.0)
    elif len(compact_terms) == 1:
        compact_obs = compact_terms[0]
    else:
        compact_obs = Hamiltonian(tuple(compact_terms))
    return compact_circuit, compact_obs, 0.0


def _compile_product_observable(
    active_qubits: tuple[int, ...],
    observable: Any,
) -> tuple[float, tuple[tuple[float, tuple[tuple[int, int], ...]], ...]]:
    """Compile an observable for O(K * |A|) analytical product-state evaluation."""
    pos_map = {q: idx for idx, q in enumerate(active_qubits)}
    const_term = 0.0
    compiled: list[tuple[float, tuple[tuple[int, int], ...]]] = []
    for term in _pauli_terms(observable):
        coeff = float(term.coefficient)
        if coeff == 0.0:
            continue
        sites = _pauli_sites(term)
        if not sites:
            const_term += coeff
            continue
        term_sites: list[tuple[int, int]] = []
        vanishes = False
        for wire, pauli in sites:
            pos = pos_map.get(int(wire))
            if pos is None:
                # Inactive qubits are in |0>: <X> = <Y> = 0, <Z> = 1.
                if pauli != "Z":
                    vanishes = True
                    break
            else:
                term_sites.append((pos, _PAULI_AXIS[pauli]))
        if vanishes:
            continue
        if not term_sites:
            const_term += coeff
        else:
            compiled.append((coeff, tuple(term_sites)))
    return const_term, tuple(compiled)


def _eval_product_core_single(
    vec: np.ndarray,
    ry_idx: np.ndarray,
    rz_idx: np.ndarray,
    const_term: float,
    compiled_terms: tuple[tuple[float, tuple[tuple[int, int], ...]], ...],
) -> float:
    """Evaluate <0| core(vec)^dagger O core(vec) |0> analytically via Bloch vectors."""
    if not compiled_terms:
        return const_term
    theta = vec[ry_idx]
    phi = vec[rz_idx]
    sin_t = np.sin(theta)
    bloch = (sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta))
    total = const_term
    for coeff, sites in compiled_terms:
        prod = coeff
        for pos, axis in sites:
            prod *= float(bloch[axis][pos])
        total += prod
    return float(total)


def _eval_product_core_batch(
    vecs: np.ndarray,
    ry_idx: np.ndarray,
    rz_idx: np.ndarray,
    const_term: float,
    compiled_terms: tuple[tuple[float, tuple[tuple[int, int], ...]], ...],
) -> np.ndarray:
    """Vectorized analytical product-state expectation for a batch of core parameter vectors."""
    batch_size = vecs.shape[0]
    totals = np.full(batch_size, const_term, dtype=np.float64)
    if not compiled_terms:
        return totals
    theta = vecs[:, ry_idx]
    phi = vecs[:, rz_idx]
    sin_t = np.sin(theta)
    bloch = (sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta))
    for coeff, sites in compiled_terms:
        prod = np.full(batch_size, coeff, dtype=np.float64)
        for pos, axis in sites:
            prod *= bloch[axis][:, pos]
        totals += prod
    return totals


# ---------------------------------------------------------------------------
# Fast in-place state/tangent kernels for QFIM Gram & identity-block adjoint
# ---------------------------------------------------------------------------


def _apply_1q_inplace(arr: np.ndarray, mat: np.ndarray, q: int, width: int) -> None:
    """Apply 2x2 matrix mat in-place to qubit q of (K, 2^width) array."""
    v = arr.reshape(arr.shape[0] * (1 << q), 2, 1 << (width - 1 - q))
    a = v[:, 0, :].copy()
    b = v[:, 1, :]
    u00, u01, u10, u11 = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
    v[:, 0, :] = u00 * a + u01 * b
    v[:, 1, :] = u10 * a + u11 * b


def _apply_diag_1q_inplace(arr: np.ndarray, d0: complex, d1: complex, q: int, width: int) -> None:
    v = arr.reshape(arr.shape[0] * (1 << q), 2, 1 << (width - 1 - q))
    if d0 != 1.0:
        v[:, 0, :] *= d0
    if d1 != 1.0:
        v[:, 1, :] *= d1


def _apply_rx_scalar_inplace(arr: np.ndarray, theta: float, q: int, width: int) -> None:
    half = 0.5 * theta
    c = math.cos(half)
    is_ = -1.0j * math.sin(half)
    v = arr.reshape(arr.shape[0] * (1 << q), 2, 1 << (width - 1 - q))
    a = v[:, 0, :].copy()
    b = v[:, 1, :]
    v[:, 0, :] = c * a + is_ * b
    v[:, 1, :] = is_ * a + c * b


def _apply_ry_scalar_inplace(arr: np.ndarray, theta: float, q: int, width: int) -> None:
    half = 0.5 * theta
    c = math.cos(half)
    s = math.sin(half)
    v = arr.reshape(arr.shape[0] * (1 << q), 2, 1 << (width - 1 - q))
    a = v[:, 0, :].copy()
    b = v[:, 1, :]
    v[:, 0, :] = c * a - s * b
    v[:, 1, :] = s * a + c * b


def _apply_rz_scalar_inplace(arr: np.ndarray, theta: float, q: int, width: int) -> None:
    half = 0.5 * theta
    p0 = complex(math.cos(half), -math.sin(half))
    p1 = p0.conjugate()
    v = arr.reshape(arr.shape[0] * (1 << q), 2, 1 << (width - 1 - q))
    v[:, 0, :] *= p0
    v[:, 1, :] *= p1


def _apply_cx_inplace_2d(arr: np.ndarray, c: int, t: int, width: int) -> None:
    k = arr.shape[0]
    if c < t:
        v = arr.reshape(k, 1 << c, 2, 1 << (t - c - 1), 2, 1 << (width - t - 1))
        tmp = v[:, :, 1, :, 0, :].copy()
        v[:, :, 1, :, 0, :] = v[:, :, 1, :, 1, :]
        v[:, :, 1, :, 1, :] = tmp
    else:
        v = arr.reshape(k, 1 << t, 2, 1 << (c - t - 1), 2, 1 << (width - c - 1))
        tmp = v[:, :, 0, :, 1, :].copy()
        v[:, :, 0, :, 1, :] = v[:, :, 1, :, 1, :]
        v[:, :, 1, :, 1, :] = tmp


def _apply_cz_inplace_2d(arr: np.ndarray, c: int, t: int, width: int) -> None:
    hi, lo = (c, t) if c < t else (t, c)
    v = arr.reshape(arr.shape[0], 1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - lo - 1))
    v[:, :, 1, :, 1, :] *= -1.0


def _apply_rxx_scalar_inplace(arr: np.ndarray, theta: float, q0: int, q1: int, width: int) -> None:
    hi, lo = (q0, q1) if q0 < q1 else (q1, q0)
    half = 0.5 * theta
    c = math.cos(half)
    is_ = -1.0j * math.sin(half)
    v = arr.reshape(arr.shape[0], 1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo))
    v00 = v[:, :, 0, :, 0, :].copy()
    v01 = v[:, :, 0, :, 1, :].copy()
    v10 = v[:, :, 1, :, 0, :].copy()
    v11 = v[:, :, 1, :, 1, :].copy()
    v[:, :, 0, :, 0, :] = c * v00 + is_ * v11
    v[:, :, 1, :, 1, :] = c * v11 + is_ * v00
    v[:, :, 0, :, 1, :] = c * v01 + is_ * v10
    v[:, :, 1, :, 0, :] = c * v10 + is_ * v01


def _apply_ry_vec_inplace(arr: np.ndarray, thetas: np.ndarray, q: int, width: int) -> None:
    half = 0.5 * thetas
    c = np.cos(half)[:, None, None]
    s = np.sin(half)[:, None, None]
    v = arr.reshape(arr.shape[0], 1 << q, 2, 1 << (width - 1 - q))
    a = v[:, :, 0, :].copy()
    b = v[:, :, 1, :]
    v[:, :, 0, :] = c * a - s * b
    v[:, :, 1, :] = s * a + c * b


def _apply_rz_vec_inplace(arr: np.ndarray, thetas: np.ndarray, q: int, width: int) -> None:
    p0 = np.exp(-0.5j * thetas)[:, None, None]
    p1 = np.conj(p0)
    v = arr.reshape(arr.shape[0], 1 << q, 2, 1 << (width - 1 - q))
    v[:, :, 0, :] *= p0
    v[:, :, 1, :] *= p1


def _apply_rxx_vec_inplace(
    arr: np.ndarray, thetas: np.ndarray, q0: int, q1: int, width: int
) -> None:
    hi, lo = (q0, q1) if q0 < q1 else (q1, q0)
    half = 0.5 * thetas
    c = np.cos(half)[:, None, None, None]
    is_ = (-1.0j * np.sin(half))[:, None, None, None]
    v = arr.reshape(arr.shape[0], 1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo))
    v00 = v[:, :, 0, :, 0, :].copy()
    v01 = v[:, :, 0, :, 1, :].copy()
    v10 = v[:, :, 1, :, 0, :].copy()
    v11 = v[:, :, 1, :, 1, :].copy()
    v[:, :, 0, :, 0, :] = c * v00 + is_ * v11
    v[:, :, 1, :, 1, :] = c * v11 + is_ * v00
    v[:, :, 0, :, 1, :] = c * v01 + is_ * v10
    v[:, :, 1, :, 0, :] = c * v10 + is_ * v01


def _eval_scalar_angle(expr: Any, scalar_local: dict[str, float]) -> float:
    if expr.op is None:
        terms = expr.terms
        if not terms:
            return float(expr.constant)
        if len(terms) == 1:
            name, coeff = terms[0]
            return float(expr.constant + coeff * scalar_local[name])
    return float(expr.evaluate(scalar_local))


def _scalar_angle_direction(
    coeffs: tuple[tuple[int, Any], ...],
    scalar_local: dict[str, float],
    tangents: np.ndarray,
) -> np.ndarray:
    dir_vec = np.zeros(tangents.shape[0], dtype=np.float64)
    for p_idx, c_expr in coeffs:
        c_val = _eval_scalar_angle(c_expr, scalar_local)
        if c_val != 0.0:
            dir_vec += c_val * tangents[:, p_idx]
    if not np.isfinite(dir_vec).all():
        raise ValidationError("Directional derivatives exceed finite real precision.")
    return dir_vec


def _fast_tangent_gram(
    plan: AdjointPlan,
    columns: dict[str, np.ndarray],
    tangents: np.ndarray,
    *,
    is_identity: bool = False,
) -> np.ndarray:
    """Compute 4 * Re[(J T)^H (I - |psi><psi|) (J T)] in a single-state tangent pass.

    Stacks the single primal statevector with the ``B`` tangent vectors into one
    ``(B + 1, 2^n)`` array so every gate acts once on the combined array and
    derivative kicks are computed on the single primal statevector.
    """
    circuit = plan.circuit
    width = int(circuit.num_qubits)
    dim = 1 << width
    batch = int(tangents.shape[0])

    scalar_local = {p: float(columns[p][0]) for p in circuit.parameters}

    st = np.zeros((batch + 1, dim), dtype=np.complex128)
    st[0, 0] = 1.0
    dpsi_buf = np.empty(dim, dtype=np.complex128)

    for op, derivs in zip(circuit.operations, plan._derivatives, strict=True):
        name = op.name
        if name == "barrier" or name == "id":
            continue
        if name == "cx":
            _apply_cx_inplace_2d(st, op.qubits[0], op.qubits[1], width)
            continue
        if name == "cz":
            _apply_cz_inplace_2d(st, op.qubits[0], op.qubits[1], width)
            continue
        if name in _FIXED_DIAG_1Q:
            mat = _FIXED[name]
            _apply_diag_1q_inplace(st, complex(mat[0, 0]), complex(mat[1, 1]), op.qubits[0], width)
            continue
        if name in _FIXED_GENERAL_1Q:
            _apply_1q_inplace(st, _FIXED[name], op.qubits[0], width)
            continue

        if name == "ry" or name == "rx" or name == "rz" or name == "p":
            q = op.qubits[0]
            theta = _eval_scalar_angle(op.params[0], scalar_local)
            if name == "ry":
                _apply_ry_scalar_inplace(st, theta, q, width)
            elif name == "rx":
                _apply_rx_scalar_inplace(st, theta, q, width)
            elif name == "rz":
                _apply_rz_scalar_inplace(st, theta, q, width)
            else:
                _apply_diag_1q_inplace(st, 1.0, complex(math.cos(theta), math.sin(theta)), q, width)
            if derivs:
                _, coeffs = derivs[0]
                vp = st[0].reshape(1 << q, 2, 1 << (width - 1 - q))
                vd = dpsi_buf.reshape(1 << q, 2, 1 << (width - 1 - q))
                if name == "ry":
                    vd[:, 0, :] = -0.5 * vp[:, 1, :]
                    vd[:, 1, :] = 0.5 * vp[:, 0, :]
                elif name == "rx":
                    vd[:, 0, :] = -0.5j * vp[:, 1, :]
                    vd[:, 1, :] = -0.5j * vp[:, 0, :]
                elif name == "rz":
                    vd[:, 0, :] = -0.5j * vp[:, 0, :]
                    vd[:, 1, :] = 0.5j * vp[:, 1, :]
                else:
                    vd[:, 0, :] = 0.0
                    vd[:, 1, :] = 1.0j * vp[:, 1, :]
                if len(coeffs) == 1 and coeffs[0][1].op is None and not coeffs[0][1].terms:
                    p_idx, c_expr = coeffs[0]
                    c_val = float(c_expr.constant)
                    if is_identity:
                        st[1 + p_idx] += c_val * dpsi_buf
                    else:
                        st[1:] += (c_val * tangents[:, p_idx])[:, None] * dpsi_buf[None, :]
                else:
                    dir_vec = _scalar_angle_direction(coeffs, scalar_local, tangents)
                    st[1:] += dir_vec[:, None] * dpsi_buf[None, :]
            continue

        if name == "rxx":
            q0, q1 = op.qubits
            theta = _eval_scalar_angle(op.params[0], scalar_local)
            _apply_rxx_scalar_inplace(st, theta, q0, q1, width)
            if derivs:
                _, coeffs = derivs[0]
                hi, lo = (q0, q1) if q0 < q1 else (q1, q0)
                vp = st[0].reshape(1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo))
                vd = dpsi_buf.reshape(1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo))
                vd[:, 0, :, 0, :] = -0.5j * vp[:, 1, :, 1, :]
                vd[:, 1, :, 1, :] = -0.5j * vp[:, 0, :, 0, :]
                vd[:, 0, :, 1, :] = -0.5j * vp[:, 1, :, 0, :]
                vd[:, 1, :, 0, :] = -0.5j * vp[:, 0, :, 1, :]
                if len(coeffs) == 1 and coeffs[0][1].op is None and not coeffs[0][1].terms:
                    p_idx, c_expr = coeffs[0]
                    c_val = float(c_expr.constant)
                    if is_identity:
                        st[1 + p_idx] += c_val * dpsi_buf
                    else:
                        st[1:] += (c_val * tangents[:, p_idx])[:, None] * dpsi_buf[None, :]
                else:
                    dir_vec = _scalar_angle_direction(coeffs, scalar_local, tangents)
                    st[1:] += dir_vec[:, None] * dpsi_buf[None, :]
            continue

        # General gate fallback (u, ryy, rzz, crx, cry, crz, cp, ccx, swap, unitary, ...)
        values = tuple(_eval_scalar_angle(arg, scalar_local) for arg in op.params)
        mat = _numpy_gate_matrix(name, values, op.matrix)
        psi_before = st[0:1].copy() if derivs else None
        if len(op.qubits) == 1:
            _apply_1q_inplace(st, mat, op.qubits[0], width)
        else:
            st = _apply_numpy(st, mat, op.qubits, width)
        if derivs:
            for arg_idx, coeffs in derivs:
                dmat = _derivative_matrix(name, values, arg_idx, mat)
                dpsi = _apply_numpy(psi_before, dmat, op.qubits, width)[0]
                dir_vec = _scalar_angle_direction(coeffs, scalar_local, tangents)
                st[1:] += dir_vec[:, None] * dpsi[None, :]

    psi = np.ascontiguousarray(st[0], dtype=np.complex128)
    dpsi_all = np.ascontiguousarray(st[1:], dtype=np.complex128)
    ov = dpsi_all.conj() @ psi
    return 4.0 * np.real(dpsi_all @ dpsi_all.conj().T - np.outer(ov, ov.conj()))


def _build_dense_hamiltonian(observable: Any, width: int) -> np.ndarray:
    """Materialize an exact (2^width, 2^width) Hermitian matrix for small-width refinement."""
    dim = 1 << width
    h_mat = np.zeros((dim, dim), dtype=np.complex128)
    for term in _pauli_terms(observable):
        coeff = float(term.coefficient)
        if coeff == 0.0:
            continue
        sites = dict(_pauli_sites(term))
        mat = np.array([[coeff]], dtype=np.complex128)
        for q in range(width):
            mat = np.kron(mat, _PAULI_MATS_2X2[sites.get(q, "I")])
        h_mat += mat
    return h_mat


def _compile_simple_tape(
    circuit: Circuit,
    name_to_idx: dict[str, int],
) -> tuple[tuple[int, int, int, int, float], ...] | None:
    """Compile a circuit of linear-angle RY/RZ/RXX gates into a flat numeric tape."""
    tape: list[tuple[int, int, int, int, float]] = []
    for op in circuit.operations:
        name = op.name
        if name == "barrier" or name == "id":
            continue
        if name == "ry":
            kind = 0
        elif name == "rz":
            kind = 1
        elif name == "rxx":
            kind = 2
        else:
            return None
        expr = op.params[0]
        if expr.op is not None or expr.constant != 0.0 or len(expr.terms) != 1:
            return None
        p_name, coeff = expr.terms[0]
        q0 = op.qubits[0]
        q1 = op.qubits[1] if kind == 2 else -1
        tape.append((kind, q0, q1, name_to_idx[p_name], float(coeff)))
    return tuple(tape)


def _spectral_effective_rank(eigenvalues: np.ndarray, tol: float) -> tuple[float, int, float]:
    """Compute von Neumann/Shannon spectral effective rank, numerical rank, and trace."""
    eigs = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0.0)
    trace = float(np.sum(eigs))
    numerical_rank = int(np.sum(eigs > tol))
    if trace <= tol:
        return 0.0, 0, trace
    probs = eigs / trace
    positive = probs[probs > 1e-15]
    entropy = max(0.0, float(-np.sum(positive * np.log(positive))))
    eff_rank = float(math.exp(entropy))
    return eff_rank, numerical_rank, trace


def _empirical_qfim_spectrum(
    circuit: Circuit,
    bindings: dict[str, float],
    *,
    max_exact_params: int,
    seed: int,
) -> np.ndarray:
    """Estimate empirical QFIM eigenvalues (exact for small p, orthonormal sketch for large p)."""
    n_params = len(circuit.parameters)
    if n_params == 0:
        return np.zeros(0, dtype=np.float64)
    qm = QuantumMetricPlan(circuit)
    columns = qm._bindings(bindings)
    budget_bytes = memory_budget(qm.max_memory_mb) * (1 << 20)

    if n_params <= max_exact_params:
        # Pure-state QFIM is 4 * Re(QGT) = 4 * Fubini-Study metric.
        f_mat = np.zeros((n_params, n_params), dtype=np.float64)
        fallback_needed = False
        for plan, indices in qm._plans:
            idx_arr = np.asarray(indices, dtype=np.intp)
            p_comp = int(idx_arr.size)
            if p_comp == 0:
                continue
            dim = 1 << int(plan.circuit.num_qubits)
            tangent_bytes = (p_comp + 1) * dim * 16
            if n_params * n_params * 8 + tangent_bytes + qm._row_mib * (1 << 20) <= budget_bytes:
                gram = _fast_tangent_gram(
                    plan,
                    columns,
                    np.eye(p_comp, dtype=np.float64),
                    is_identity=True,
                )
                f_mat[np.ix_(idx_arr, idx_arr)] += gram
            else:
                fallback_needed = True
                break
        if fallback_needed:
            f_mat = 4.0 * qm.matrix(bindings)
        if not np.isfinite(f_mat).all():
            raise ValidationError("Quantum metric products exceed finite real precision.")
        f_mat = 0.5 * (f_mat + f_mat.T)
        try:
            return np.linalg.eigvalsh(f_mat)
        except np.linalg.LinAlgError as exc:
            raise ValidationError("QFIM eigendecomposition failed to converge.") from exc

    # Randomized orthonormal subspace projection for large parameter counts.
    rng = np.random.default_rng(seed + 104729)
    sketch_dim = min(n_params, max_exact_params)
    gaussian = rng.standard_normal((n_params, sketch_dim))
    q_basis, _ = np.linalg.qr(gaussian, mode="reduced")

    small = np.zeros((sketch_dim, sketch_dim), dtype=np.float64)
    fallback_needed = False
    for plan, indices in qm._plans:
        idx_arr = np.asarray(indices, dtype=np.intp)
        p_comp = int(idx_arr.size)
        if p_comp == 0:
            continue
        dim = 1 << int(plan.circuit.num_qubits)
        tangent_bytes = (sketch_dim + 1) * dim * 16
        if sketch_dim * sketch_dim * 8 + tangent_bytes + qm._row_mib * (1 << 20) <= budget_bytes:
            q_sub = np.ascontiguousarray(q_basis[idx_arr, :].T, dtype=np.float64)
            small += _fast_tangent_gram(plan, columns, q_sub, is_identity=False)
        else:
            fallback_needed = True
            break

    if fallback_needed:
        projected = np.empty((n_params, sketch_dim), dtype=np.float64)
        for col in range(sketch_dim):
            projected[:, col] = 4.0 * qm._product(columns, q_basis[:, col])
        small = q_basis.T @ projected

    if not np.isfinite(small).all():
        raise ValidationError("Quantum metric products exceed finite real precision.")
    small = 0.5 * (small + small.T)
    # Rescale trace-preservingly to represent the full parameter space.
    try:
        return np.linalg.eigvalsh(small) * (n_params / sketch_dim)
    except np.linalg.LinAlgError as exc:
        raise ValidationError("QFIM eigendecomposition failed to converge.") from exc


def _eval_expectation(circuit: Circuit, observable: Any, bindings: Mapping[str, float]) -> float:
    return float(np.real(dense_expectation(circuit, observable, bindings)))


@dataclass(frozen=True)
class TrainabilityDiagnosis:
    """Online barren-plateau and trainability diagnosis for a parameterized circuit."""

    num_qubits: int
    num_parameters: int
    num_operations: int
    num_entangling_gates: int
    entangling_density: float
    local_grad_variance: float
    mean_grad_norm: float
    mean_sq_grad: float
    grad_variances: tuple[tuple[str, float], ...]
    qfim_effective_rank: float
    qfim_numerical_rank: int
    qfim_rank_ratio: float
    qfim_trace: float
    lightcone_gates: int
    prunable_gates: int
    barren_plateau_risk: float
    barren_plateau_detected: bool
    recommended_strategy: str
    n_probes: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": self.num_qubits,
            "num_parameters": self.num_parameters,
            "num_operations": self.num_operations,
            "num_entangling_gates": self.num_entangling_gates,
            "entangling_density": self.entangling_density,
            "local_grad_variance": self.local_grad_variance,
            "mean_grad_norm": self.mean_grad_norm,
            "mean_sq_grad": self.mean_sq_grad,
            "grad_variances": dict(self.grad_variances),
            "qfim_effective_rank": self.qfim_effective_rank,
            "qfim_numerical_rank": self.qfim_numerical_rank,
            "qfim_rank_ratio": self.qfim_rank_ratio,
            "qfim_trace": self.qfim_trace,
            "lightcone_gates": self.lightcone_gates,
            "prunable_gates": self.prunable_gates,
            "barren_plateau_risk": self.barren_plateau_risk,
            "barren_plateau_detected": self.barren_plateau_detected,
            "recommended_strategy": self.recommended_strategy,
            "n_probes": self.n_probes,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class HealingReport:
    """Structured result of a self-healing compilation pass."""

    original_circuit: Circuit
    healed_circuit: Circuit
    original_params: dict[str, float]
    healed_params: dict[str, float]
    requested_strategy: str
    strategy_applied: str
    diagnosis_before: TrainabilityDiagnosis
    diagnosis_after: TrainabilityDiagnosis
    expectation_before: float
    expectation_after: float
    expectation_error: float
    gates_before: int
    gates_after: int
    gates_pruned: int
    grad_variance_ratio: float
    risk_reduction: float
    semantics_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_strategy": self.requested_strategy,
            "strategy_applied": self.strategy_applied,
            "expectation_before": self.expectation_before,
            "expectation_after": self.expectation_after,
            "expectation_error": self.expectation_error,
            "gates_before": self.gates_before,
            "gates_after": self.gates_after,
            "gates_pruned": self.gates_pruned,
            "grad_variance_ratio": self.grad_variance_ratio,
            "risk_reduction": self.risk_reduction,
            "semantics_preserved": self.semantics_preserved,
            "diagnosis_before": self.diagnosis_before.to_dict(),
            "diagnosis_after": self.diagnosis_after.to_dict(),
        }


class SelfHealingAnsatzCompiler:
    """Adaptive barren-plateau diagnosing and self-healing quantum circuit compiler."""

    def __init__(
        self,
        *,
        risk_threshold: float = 0.55,
        probe_radius: float = 0.3,
        qfim_tol: float = 1e-10,
        qfim_max_exact_params: int = 48,
        n_identity_blocks: int = 1,
        default_n_probes: int = 8,
    ) -> None:
        threshold = float(real(risk_threshold))
        if not 0.0 < threshold < 1.0:
            raise ValidationError("risk_threshold must lie strictly in (0, 1).")
        radius = float(real(probe_radius))
        if radius <= 0.0:
            raise ValidationError("probe_radius must be strictly positive.")
        tol = float(real(qfim_tol))
        if tol <= 0.0:
            raise ValidationError("qfim_tol must be strictly positive.")
        self.risk_threshold = threshold
        self.probe_radius = radius
        self.qfim_tol = tol
        self.qfim_max_exact_params = integer(qfim_max_exact_params, "qfim_max_exact_params", 1)
        self.n_identity_blocks = integer(n_identity_blocks, "n_identity_blocks", 1)
        self.default_n_probes = integer(default_n_probes, "default_n_probes", 2)

    @staticmethod
    def backward_lightcone_mask(circuit: Circuit, observable: Any) -> tuple[bool, ...]:
        """Return boolean mask of operations inside the observable's backward causal lightcone."""
        _validate_circuit_and_observable(circuit, observable)
        return _backward_lightcone_mask(circuit, observable)

    def _diagnose_internal(
        self,
        circuit: Circuit,
        observable: Any,
        bindings: dict[str, float],
        *,
        probes_count: int,
        seed_val: int,
        need_expectation: bool,
    ) -> tuple[TrainabilityDiagnosis, float, tuple[bool, ...]]:
        num_qubits = circuit.num_qubits
        param_names = circuit.parameters
        num_params = len(param_names)

        num_ops = 0
        num_entangling = 0
        for op in circuit.operations:
            if op.name != "barrier":
                num_ops += 1
                if len(op.qubits) >= 2:
                    num_entangling += 1
        entangling_density = float(num_entangling / num_ops) if num_ops > 0 else 0.0

        mask = _backward_lightcone_mask(circuit, observable)
        lightcone_gates = int(sum(mask))
        prunable_gates = max(0, num_ops - lightcone_gates)

        if num_params == 0:
            prunable_ratio = float(prunable_gates / num_ops) if num_ops > 0 else 0.0
            risk = float(np.clip(0.2 * prunable_ratio, 0.0, 1.0))
            recommended = "lightcone_prune" if prunable_gates > 0 else "none"
            exp_val = 0.0
            if need_expectation:
                compact_c, compact_o, const_val = _compact_circuit_and_observable(
                    circuit, observable, mask=mask
                )
                exp_val = (
                    const_val if compact_c is None else _eval_expectation(compact_c, compact_o, {})
                )
            diag = TrainabilityDiagnosis(
                num_qubits=num_qubits,
                num_parameters=0,
                num_operations=num_ops,
                num_entangling_gates=num_entangling,
                entangling_density=entangling_density,
                local_grad_variance=0.0,
                mean_grad_norm=0.0,
                mean_sq_grad=0.0,
                grad_variances=(),
                qfim_effective_rank=0.0,
                qfim_numerical_rank=0,
                qfim_rank_ratio=0.0,
                qfim_trace=0.0,
                lightcone_gates=lightcone_gates,
                prunable_gates=prunable_gates,
                barren_plateau_risk=risk,
                barren_plateau_detected=risk > self.risk_threshold,
                recommended_strategy=recommended,
                n_probes=probes_count,
                seed=seed_val,
            )
            return diag, exp_val, mask

        # Build local probe batch: probe 0 is the exact operating point; remaining probes
        # sample local Gaussian perturbations around params.
        rng = np.random.default_rng(seed_val)
        base_vec = np.fromiter(
            (bindings[name] for name in param_names), dtype=np.float64, count=num_params
        )
        deltas = rng.normal(0.0, self.probe_radius, size=(probes_count - 1, num_params))
        probe_matrix = np.empty((probes_count, num_params), dtype=np.float64)
        probe_matrix[0] = base_vec
        probe_matrix[1:] = base_vec[None, :] + deltas

        # Evaluate probe gradients and probe-0 expectation on the compact causal lightcone.
        compact_c, compact_o, const_val = _compact_circuit_and_observable(
            circuit, observable, mask=mask
        )
        grads = np.zeros((probes_count, num_params), dtype=np.float64)
        exp_val = const_val
        if compact_c is not None:
            lc_names = compact_c.parameters
            if not lc_names:
                if need_expectation:
                    exp_val = _eval_expectation(compact_c, compact_o, {})
            else:
                name_to_col = {name: idx for idx, name in enumerate(param_names)}
                lc_cols = np.fromiter(
                    (name_to_col[name] for name in lc_names),
                    dtype=np.intp,
                    count=len(lc_names),
                )
                plan = AdjointPlan(compact_c, (compact_o,))
                chunk_size = plan._chunk_size(probes_count, None)
                cotangents = np.ones((probes_count, 1), dtype=np.float64)
                width_c = compact_c.num_qubits
                max_diag_bytes = plan._max_diag_bytes()
                n_lc = len(lc_names)
                same_order = n_lc == num_params and lc_names == param_names

                for start in range(0, probes_count, chunk_size):
                    end = min(start + chunk_size, probes_count)
                    local = {
                        name: probe_matrix[start:end, int(col)]
                        for name, col in zip(lc_names, lc_cols, strict=True)
                    }
                    state = _forward(
                        compact_c,
                        local,
                        end - start,
                        max_memory_mb=plan.max_memory_mb,
                        _schedule=plan._schedule,
                    )
                    costate = _costate_fast(
                        state,
                        plan.observables,
                        cotangents[start:end],
                        plan._fast_obs,
                        width_c,
                        plan._diag_cache,
                        max_diag_bytes,
                        plan._costate_terms,
                    )
                    if start == 0 and need_expectation:
                        exp_val = float(np.real(np.vdot(state[0], costate[0])))
                    chunk_grads = _reverse(
                        compact_c,
                        local,
                        state,
                        costate,
                        plan._derivatives,
                        n_lc,
                        _schedule=plan._schedule,
                    )
                    if same_order:
                        grads[start:end] = chunk_grads
                    else:
                        grads[start:end, lc_cols] = chunk_grads

        per_param_var = np.var(grads, axis=0, ddof=1)
        local_grad_var = float(np.mean(per_param_var))
        mean_grad_norm = float(np.mean(np.linalg.norm(grads, axis=1)))
        mean_sq_grad = float(np.mean(grads * grads))
        grad_variances = tuple(
            (name, float(per_param_var[idx])) for idx, name in enumerate(param_names)
        )

        eigs = _empirical_qfim_spectrum(
            circuit,
            bindings,
            max_exact_params=self.qfim_max_exact_params,
            seed=seed_val,
        )
        eff_rank, num_rank, qfim_trace = _spectral_effective_rank(eigs, self.qfim_tol)
        spec_dim = max(int(eigs.size), 1)
        rank_ratio = float(np.clip(eff_rank / spec_dim, 0.0, 1.0))

        # Composite barren-plateau risk score in [0, 1]:
        #   1) Vanishing gradient signal (dominant factor)
        grad_signal = max(local_grad_var, 0.5 * mean_sq_grad)
        grad_risk = 1.0 / (1.0 + (grad_signal / 0.015) ** 0.8)

        #   2) Empirical QFIM rank collapse / degeneracy
        trace_activity = 1.0 - math.exp(-qfim_trace / max(float(num_params), 1.0))
        qfim_risk = 1.0 - rank_ratio * trace_activity

        #   3) Structural entanglement depth & out-of-lightcone redundancy
        depth_factor = 1.0 - math.exp(-num_entangling / max(2.0 * num_qubits, 1.0))
        prunable_ratio = float(prunable_gates / num_ops) if num_ops > 0 else 0.0
        struct_risk = float(
            np.clip(0.65 * entangling_density * depth_factor + 0.35 * prunable_ratio, 0.0, 1.0)
        )

        bp_risk = float(np.clip(0.58 * grad_risk + 0.22 * qfim_risk + 0.20 * struct_risk, 0.0, 1.0))
        bp_detected = bp_risk > self.risk_threshold

        if bp_detected and prunable_gates > 0:
            recommended = "lightcone_prune+identity_block"
        elif bp_detected:
            recommended = "identity_block"
        elif prunable_gates > 0:
            recommended = "lightcone_prune"
        else:
            recommended = "none"

        diag = TrainabilityDiagnosis(
            num_qubits=num_qubits,
            num_parameters=num_params,
            num_operations=num_ops,
            num_entangling_gates=num_entangling,
            entangling_density=entangling_density,
            local_grad_variance=local_grad_var,
            mean_grad_norm=mean_grad_norm,
            mean_sq_grad=mean_sq_grad,
            grad_variances=grad_variances,
            qfim_effective_rank=eff_rank,
            qfim_numerical_rank=num_rank,
            qfim_rank_ratio=rank_ratio,
            qfim_trace=qfim_trace,
            lightcone_gates=lightcone_gates,
            prunable_gates=prunable_gates,
            barren_plateau_risk=bp_risk,
            barren_plateau_detected=bp_detected,
            recommended_strategy=recommended,
            n_probes=probes_count,
            seed=seed_val,
        )
        return diag, exp_val, mask

    def diagnose(
        self,
        circuit: Circuit,
        observable: Any,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
        *,
        n_probes: int = 8,
        seed: int | None = None,
    ) -> TrainabilityDiagnosis:
        """Online diagnosis of local gradient variance, entangling density, QFIM rank, and BP
        risk.
        """
        seed = resolve_seed(seed)
        _validate_circuit_and_observable(circuit, observable)
        probes_count = integer(n_probes, "n_probes", 2)
        seed_val = integer(seed, "seed", 0)
        bindings = _normalize_params(circuit, params)
        diag, _, _ = self._diagnose_internal(
            circuit,
            observable,
            bindings,
            probes_count=probes_count,
            seed_val=seed_val,
            need_expectation=False,
        )
        return diag

    def _build_identity_block_ansatz(
        self,
        num_qubits: int,
        active_qubits: tuple[int, ...],
        observable: Any,
        target_expectation: float,
        seed: int,
    ) -> tuple[Circuit, dict[str, float]]:
        """Construct a function-preserving shallow core + identity-initialized V(a) V^dagger(b)
        blocks.
        """
        if not active_qubits:
            return Circuit(num_qubits), {}

        rng = np.random.default_rng(seed)
        # Calibrate shallow core parameters analytically via Bloch vectors (O(K * |A|)).
        core_params, residual = self._calibrate_core_params(
            None, active_qubits, observable, target_expectation, rng
        )

        # Build full healed circuit in one O(G) pass: calibrated shallow core + identity blocks.
        ops = []
        for q in active_qubits:
            ops.append(_fast_op("ry", (q,), (_fast_expression(Parameter(f"heal_core_ry_{q}")),)))
            ops.append(_fast_op("rz", (q,), (_fast_expression(Parameter(f"heal_core_rz_{q}")),)))

        healed_params = dict(core_params)
        for blk in range(self.n_identity_blocks):
            f_rxx_names: list[tuple[str, str, int, int]] = []
            for idx in range(len(active_qubits) - 1):
                qa, qb = active_qubits[idx], active_qubits[idx + 1]
                f_name = f"heal_ib{blk}_f_rxx_{qa}_{qb}"
                b_name = f"heal_ib{blk}_b_rxx_{qa}_{qb}"
                ops.append(_fast_op("rxx", (qa, qb), (_fast_expression(Parameter(f_name)),)))
                f_rxx_names.append((f_name, b_name, qa, qb))

            f_ry_names: list[tuple[str, str, int]] = []
            for q in active_qubits:
                f_name = f"heal_ib{blk}_f_ry_{q}"
                b_name = f"heal_ib{blk}_b_ry_{q}"
                ops.append(_fast_op("ry", (q,), (_fast_expression(Parameter(f_name)),)))
                f_ry_names.append((f_name, b_name, q))

            # Exact reverse adjoint V^dagger(beta) with independent parameters beta initialized =
            # alpha.
            for f_name, b_name, q in reversed(f_ry_names):
                ops.append(_fast_op("ry", (q,), (_fast_expression(-Parameter(b_name)),)))
                val = float(rng.uniform(-0.25, 0.25))
                healed_params[f_name] = val
                healed_params[b_name] = val

            for f_name, b_name, qa, qb in reversed(f_rxx_names):
                ops.append(_fast_op("rxx", (qa, qb), (_fast_expression(-Parameter(b_name)),)))
                val = float(rng.uniform(-0.25, 0.25))
                healed_params[f_name] = val
                healed_params[b_name] = val

        healed_circuit = _spawn_circuit(
            num_qubits, OperationBuffer.from_tuple(tuple(ops)), 0, _ZERO_PHASE
        )

        # If target_expectation lay outside product-state energies (e.g. an entangled
        # multi-term Hamiltonian eigenstate), refine via adjoint gradient descent on the full
        # circuit.
        if residual > 1e-9:
            healed_params = self._refine_entangled_expectation(
                healed_circuit, observable, healed_params, target_expectation, seed=seed
            )

        return healed_circuit, healed_params

    def _calibrate_core_params(
        self,
        core_circuit: Circuit | None,
        active_qubits: tuple[int, ...],
        observable: Any,
        target_expectation: float,
        rng: np.random.Generator,
    ) -> tuple[dict[str, float], float]:
        """Find shallow core parameters matching target_expectation with non-vanishing slope."""
        if core_circuit is not None:
            names = core_circuit.parameters
        else:
            raw_names: list[str] = []
            for q in active_qubits:
                raw_names.append(f"heal_core_ry_{q}")
                raw_names.append(f"heal_core_rz_{q}")
            names = tuple(sorted(raw_names))

        name_to_idx = {n: i for i, n in enumerate(names)}
        ry_idx = np.fromiter(
            (name_to_idx[f"heal_core_ry_{q}"] for q in active_qubits),
            dtype=np.intp,
            count=len(active_qubits),
        )
        rz_idx = np.fromiter(
            (name_to_idx[f"heal_core_rz_{q}"] for q in active_qubits),
            dtype=np.intp,
            count=len(active_qubits),
        )
        const_term, compiled_terms = _compile_product_observable(active_qubits, observable)

        pauli_map = _dominant_pauli_map(observable)
        pivot = active_qubits[0]

        def make_aligned_vec(pivot_ry: float, pivot_rz: float) -> np.ndarray:
            vec = np.zeros(len(names), dtype=np.float64)
            for q in active_qubits:
                if q == pivot:
                    vec[name_to_idx[f"heal_core_ry_{q}"]] = pivot_ry
                    vec[name_to_idx[f"heal_core_rz_{q}"]] = pivot_rz
                else:
                    basis = pauli_map.get(q, "Z")
                    if basis == "X":
                        vec[name_to_idx[f"heal_core_ry_{q}"]] = 0.5 * math.pi
                    elif basis == "Y":
                        vec[name_to_idx[f"heal_core_ry_{q}"]] = 0.5 * math.pi
                        vec[name_to_idx[f"heal_core_rz_{q}"]] = 0.5 * math.pi
            return vec

        # Structured pivot candidates first (preserves O(1) slope without cos^(n-1) decay).
        pivot_basis = pauli_map.get(pivot, "Z")
        if pivot_basis == "X":
            structured = np.stack(
                (
                    make_aligned_vec(-0.5 * math.pi, 0.0),
                    make_aligned_vec(0.0, 0.0),
                    make_aligned_vec(0.5 * math.pi, 0.0),
                ),
                axis=0,
            )
        elif pivot_basis == "Y":
            structured = np.stack(
                (
                    make_aligned_vec(0.5 * math.pi, -0.5 * math.pi),
                    make_aligned_vec(0.5 * math.pi, 0.0),
                    make_aligned_vec(0.5 * math.pi, 0.5 * math.pi),
                ),
                axis=0,
            )
        else:
            structured = np.stack(
                (
                    make_aligned_vec(0.0, 0.0),
                    make_aligned_vec(0.5 * math.pi, 0.0),
                    make_aligned_vec(math.pi, 0.0),
                ),
                axis=0,
            )

        struct_vals = _eval_product_core_batch(
            structured, ry_idx, rz_idx, const_term, compiled_terms
        )
        candidates: list[tuple[np.ndarray, float]] = [
            (structured[i], float(struct_vals[i])) for i in range(structured.shape[0])
        ]

        def find_bracket(pool: list[tuple[np.ndarray, float]]):
            lo_pair = None
            hi_pair = None
            for vec, val in pool:
                if val <= target_expectation:
                    if lo_pair is None or val > lo_pair[1]:
                        lo_pair = (vec, val)
                if val >= target_expectation:
                    if hi_pair is None or val < hi_pair[1]:
                        hi_pair = (vec, val)
            return lo_pair, hi_pair

        lo_pair, hi_pair = find_bracket(candidates)
        if lo_pair is None or hi_pair is None:
            rand_vecs = rng.uniform(-math.pi, math.pi, size=(24, len(names)))
            rand_vals = _eval_product_core_batch(
                rand_vecs, ry_idx, rz_idx, const_term, compiled_terms
            )
            for i in range(24):
                candidates.append((rand_vecs[i], float(rand_vals[i])))
            lo_pair, hi_pair = find_bracket(candidates)

        if lo_pair is not None and hi_pair is not None:
            v_lo, f_lo = lo_pair
            v_hi, f_hi = hi_pair
            if abs(f_lo - target_expectation) <= 1e-13:
                best_vec, best_err = v_lo, abs(f_lo - target_expectation)
            elif abs(f_hi - target_expectation) <= 1e-13:
                best_vec, best_err = v_hi, abs(f_hi - target_expectation)
            else:
                t_lo, t_hi = 0.0, 1.0
                best_vec = v_lo
                best_err = abs(f_lo - target_expectation)
                for _ in range(60):
                    t_mid = 0.5 * (t_lo + t_hi)
                    v_mid = (1.0 - t_mid) * v_lo + t_mid * v_hi
                    f_mid = _eval_product_core_single(
                        v_mid, ry_idx, rz_idx, const_term, compiled_terms
                    )
                    err = abs(f_mid - target_expectation)
                    if err < best_err:
                        best_err = err
                        best_vec = v_mid
                    if err < 1e-13:
                        break
                    if f_mid < target_expectation:
                        t_lo = t_mid
                    else:
                        t_hi = t_mid
            return {name: float(best_vec[i]) for i, name in enumerate(names)}, best_err

        # Pick closest candidate if target lies outside product-state range.
        best_vec, best_val = min(candidates, key=lambda pair: abs(pair[1] - target_expectation))
        return {name: float(best_vec[i]) for i, name in enumerate(names)}, abs(
            best_val - target_expectation
        )

    def _refine_entangled_expectation(
        self,
        circuit: Circuit,
        observable: Any,
        params: dict[str, float],
        target_expectation: float,
        *,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Damped Newton/gradient refinement when target_expectation requires entanglement."""
        seed = resolve_seed(seed)
        compact_c, compact_o, _ = _compact_circuit_and_observable(circuit, observable)
        work_circuit = circuit if compact_c is None else compact_c
        work_observable = observable if compact_c is None else compact_o

        names = work_circuit.parameters
        n_params = len(names)
        if n_params == 0:
            return dict(params)

        name_to_idx = {n: i for i, n in enumerate(names)}
        init_vec = np.fromiter((params[n] for n in names), dtype=np.float64, count=n_params)
        width = work_circuit.num_qubits
        dim = 1 << width
        rng = np.random.default_rng(seed + 7919)

        # Ultra-fast flat-tape adjoint path for RY/RZ/RXX identity-block circuits.
        tape = _compile_simple_tape(work_circuit, name_to_idx)
        if tape is not None and width <= 14:
            rev_tape = tape[::-1]
            h_mat = _build_dense_hamiltonian(work_observable, width) if width <= 7 else None
            plan = None if h_mat is not None else AdjointPlan(work_circuit, (work_observable,))
            cotangent = np.ones((1, 1), dtype=np.float64)
            max_diag_bytes = 0 if plan is None else plan._max_diag_bytes()

            def forward_batch(vecs: np.ndarray) -> np.ndarray:
                b = vecs.shape[0]
                states = np.zeros((b, dim), dtype=np.complex128)
                states[:, 0] = 1.0
                if b == 1:
                    row = vecs[0]
                    for kind, q0, q1, pidx, coeff in tape:
                        th = coeff * float(row[pidx])
                        if kind == 0:
                            _apply_ry_scalar_inplace(states, th, q0, width)
                        elif kind == 1:
                            _apply_rz_scalar_inplace(states, th, q0, width)
                        else:
                            _apply_rxx_scalar_inplace(states, th, q0, q1, width)
                else:
                    for kind, q0, q1, pidx, coeff in tape:
                        ths = coeff * vecs[:, pidx]
                        if kind == 0:
                            _apply_ry_vec_inplace(states, ths, q0, width)
                        elif kind == 1:
                            _apply_rz_vec_inplace(states, ths, q0, width)
                        else:
                            _apply_rxx_vec_inplace(states, ths, q0, q1, width)
                return states

            def eval_costate_and_val(state_1d: np.ndarray) -> tuple[np.ndarray, float]:
                if h_mat is not None:
                    lam = h_mat @ state_1d
                    return lam, float(np.real(np.vdot(state_1d, lam)))
                assert plan is not None
                lam = _costate_fast(
                    state_1d[None, :],
                    plan.observables,
                    cotangent,
                    plan._fast_obs,
                    width,
                    plan._diag_cache,
                    max_diag_bytes,
                    plan._costate_terms,
                )[0]
                return lam, float(np.real(np.vdot(state_1d, lam)))

            def eval_vals_batch(states: np.ndarray) -> np.ndarray:
                if h_mat is not None:
                    return np.real(np.sum(states.conj() * (states @ h_mat.T), axis=1))
                assert plan is not None
                return _expectations_from_state(states, plan.observables, width, _NUMPY_OPS)[:, 0]

            def reverse_grad(
                vec: np.ndarray, state_1d: np.ndarray, lam_1d: np.ndarray
            ) -> np.ndarray:
                pair = np.empty((2, dim), dtype=np.complex128)
                pair[0] = state_1d
                pair[1] = lam_1d
                grad = np.zeros(n_params, dtype=np.float64)
                for kind, q0, q1, pidx, coeff in rev_tape:
                    th = coeff * float(vec[pidx])
                    if kind == 0:
                        vp = pair[0].reshape(1 << q0, 2, 1 << (width - 1 - q0))
                        vl = pair[1].reshape(1 << q0, 2, 1 << (width - 1 - q0))
                        g = float(
                            np.real(
                                np.vdot(vl[:, 1, :], vp[:, 0, :])
                                - np.vdot(vl[:, 0, :], vp[:, 1, :])
                            )
                        )
                        grad[pidx] += coeff * g
                        _apply_ry_scalar_inplace(pair, -th, q0, width)
                    elif kind == 1:
                        vp = pair[0].reshape(1 << q0, 2, 1 << (width - 1 - q0))
                        vl = pair[1].reshape(1 << q0, 2, 1 << (width - 1 - q0))
                        g = float(
                            np.imag(
                                np.vdot(vl[:, 0, :], vp[:, 0, :])
                                - np.vdot(vl[:, 1, :], vp[:, 1, :])
                            )
                        )
                        grad[pidx] += coeff * g
                        _apply_rz_scalar_inplace(pair, -th, q0, width)
                    else:
                        hi, lo = (q0, q1) if q0 < q1 else (q1, q0)
                        vp = pair[0].reshape(
                            1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo)
                        )
                        vl = pair[1].reshape(
                            1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (width - 1 - lo)
                        )
                        g = float(
                            np.imag(
                                np.vdot(vl[:, 0, :, 0, :], vp[:, 1, :, 1, :])
                                + np.vdot(vl[:, 0, :, 1, :], vp[:, 1, :, 0, :])
                                + np.vdot(vl[:, 1, :, 0, :], vp[:, 0, :, 1, :])
                                + np.vdot(vl[:, 1, :, 1, :], vp[:, 0, :, 0, :])
                            )
                        )
                        grad[pidx] += coeff * g
                        _apply_rxx_scalar_inplace(pair, -th, q0, q1, width)
                return grad

            init_state = forward_batch(init_vec[None, :])[0]
            init_lam, init_val = eval_costate_and_val(init_state)
            best_vec = init_vec.copy()
            best_err = abs(init_val - target_expectation)

            for restart in range(6):
                if restart == 0:
                    vec = init_vec.copy()
                    cur_state, cur_lam, cur_val = init_state, init_lam, init_val
                else:
                    vec = rng.uniform(-0.8, 0.8, size=n_params)
                    cur_state = forward_batch(vec[None, :])[0]
                    cur_lam, cur_val = eval_costate_and_val(cur_state)
                stalled = 0
                for _ in range(150):
                    diff = cur_val - target_expectation
                    err = abs(diff)
                    if err < best_err:
                        best_err = err
                        best_vec = vec.copy()
                    if err < 1e-10:
                        out = dict(params)
                        for i, n in enumerate(names):
                            out[n] = float(best_vec[i])
                        return out
                    if cur_lam is None:
                        cur_lam, _ = eval_costate_and_val(cur_state)
                    grad = reverse_grad(vec, cur_state, cur_lam)
                    gnorm_sq = float(np.dot(grad, grad))
                    if gnorm_sq < 1e-14:
                        vec = vec + rng.normal(0.0, 0.25, size=n_params)
                        stalled += 1
                        if stalled >= 3:
                            break
                        cur_state = forward_batch(vec[None, :])[0]
                        cur_lam, cur_val = eval_costate_and_val(cur_state)
                        continue
                    damping = max(1e-14, min(1e-8, 0.1 * gnorm_sq))
                    step = (diff / (gnorm_sq + damping)) * grad
                    step_norm = float(np.linalg.norm(step))
                    if step_norm > 0.6:
                        step *= 0.6 / step_norm

                    cands = vec[None, :] - _LINE_SEARCH_ALPHAS[:, None] * step[None, :]
                    cand_states = forward_batch(cands)
                    cand_vals = eval_vals_batch(cand_states)
                    chosen_k = 6
                    for k in range(6):
                        if abs(float(cand_vals[k]) - target_expectation) < err:
                            chosen_k = k
                            break
                    vec = cands[chosen_k]
                    cur_val = float(cand_vals[chosen_k])
                    cur_state = cand_states[chosen_k]
                    cur_lam = None
                if best_err < 1e-10:
                    break

            out = dict(params)
            for i, n in enumerate(names):
                out[n] = float(best_vec[i])
            return out

        # General AdjointPlan fallback for arbitrary circuits.
        plan = AdjointPlan(work_circuit, (work_observable,))
        cotangent = np.ones((1, 1), dtype=np.float64)
        max_diag_bytes = plan._max_diag_bytes()

        def eval_state_and_val(vec: np.ndarray):
            local = {n: vec[i : i + 1] for i, n in enumerate(names)}
            state = _forward(
                work_circuit,
                local,
                1,
                max_memory_mb=plan.max_memory_mb,
                _schedule=plan._schedule,
            )
            costate = _costate_fast(
                state,
                plan.observables,
                cotangent,
                plan._fast_obs,
                width,
                plan._diag_cache,
                max_diag_bytes,
                plan._costate_terms,
            )
            val = float(np.real(np.vdot(state[0], costate[0])))
            return state, costate, val

        init_state, init_costate, init_val = eval_state_and_val(init_vec)
        best_vec = init_vec.copy()
        best_err = abs(init_val - target_expectation)

        for restart in range(6):
            if restart == 0:
                vec = init_vec.copy()
                cur_state, cur_costate, cur_val = init_state, init_costate, init_val
            else:
                vec = rng.uniform(-0.8, 0.8, size=n_params)
                cur_state, cur_costate, cur_val = eval_state_and_val(vec)
            stalled = 0
            for _ in range(150):
                diff = cur_val - target_expectation
                err = abs(diff)
                if err < best_err:
                    best_err = err
                    best_vec = vec.copy()
                if err < 1e-10:
                    out = dict(params)
                    for i, n in enumerate(names):
                        out[n] = float(best_vec[i])
                    return out
                if cur_costate is None:
                    cur_costate = _costate_fast(
                        cur_state,
                        plan.observables,
                        cotangent,
                        plan._fast_obs,
                        width,
                        plan._diag_cache,
                        max_diag_bytes,
                        plan._costate_terms,
                    )
                local = {n: vec[i : i + 1] for i, n in enumerate(names)}
                grad = _reverse(
                    work_circuit,
                    local,
                    cur_state,
                    cur_costate,
                    plan._derivatives,
                    n_params,
                    _schedule=plan._schedule,
                )[0]
                gnorm_sq = float(np.dot(grad, grad))
                if gnorm_sq < 1e-14:
                    vec = vec + rng.normal(0.0, 0.25, size=n_params)
                    stalled += 1
                    if stalled >= 3:
                        break
                    cur_state, cur_costate, cur_val = eval_state_and_val(vec)
                    continue
                damping = max(1e-14, min(1e-8, 0.1 * gnorm_sq))
                step = (diff / (gnorm_sq + damping)) * grad
                step_norm = float(np.linalg.norm(step))
                if step_norm > 0.6:
                    step *= 0.6 / step_norm

                cands = vec[None, :] - _LINE_SEARCH_ALPHAS[:, None] * step[None, :]
                cand_local = {n: cands[:, i] for i, n in enumerate(names)}
                cand_states = _forward(
                    work_circuit,
                    cand_local,
                    7,
                    max_memory_mb=plan.max_memory_mb,
                    _schedule=plan._schedule,
                )
                cand_vals = _expectations_from_state(
                    cand_states, plan.observables, width, _NUMPY_OPS
                )[:, 0]
                chosen_k = 6
                for k in range(6):
                    if abs(float(cand_vals[k]) - target_expectation) < err:
                        chosen_k = k
                        break
                vec = cands[chosen_k]
                cur_val = float(cand_vals[chosen_k])
                cur_state = cand_states[chosen_k : chosen_k + 1]
                cur_costate = None
            if best_err < 1e-10:
                break

        out = dict(params)
        for i, n in enumerate(names):
            out[n] = float(best_vec[i])
        return out

    def heal(
        self,
        circuit: Circuit,
        observable: Any,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
        *,
        strategy: str = "auto",
        seed: int | None = None,
    ) -> HealingReport:
        """Apply self-healing compilation pass to mitigate barren plateaus."""
        seed = resolve_seed(seed)
        num_qubits = _validate_circuit_and_observable(circuit, observable)
        chosen = _require_choice(strategy, _STRATEGIES, "strategy")
        seed_val = integer(seed, "seed", 0)
        orig_bindings = _normalize_params(circuit, params)

        diag_before, exp_before, mask_before = self._diagnose_internal(
            circuit,
            observable,
            orig_bindings,
            probes_count=self.default_n_probes,
            seed_val=seed_val,
            need_expectation=True,
        )
        gates_before = diag_before.num_operations

        diag_after: TrainabilityDiagnosis | None = None
        exp_after: float | None = None

        if chosen == "lightcone_prune":
            healed_circuit, _ = _prune_lightcone_circuit(circuit, observable, mask=mask_before)
            healed_bindings = {name: orig_bindings[name] for name in healed_circuit.parameters}
            applied = "lightcone_prune"
            tol_semantics = 1e-11
        elif chosen == "identity_block":
            active_qubits = _observable_support(observable)
            healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                num_qubits,
                active_qubits,
                observable,
                exp_before,
                seed_val,
            )
            applied = "identity_block"
            tol_semantics = 1e-8
        else:
            # strategy == "auto"
            pruned_circuit, pruned_count = _prune_lightcone_circuit(
                circuit, observable, mask=mask_before
            )
            pruned_bindings = {name: orig_bindings[name] for name in pruned_circuit.parameters}
            if pruned_count > 0:
                diag_pruned, exp_pruned, _ = self._diagnose_internal(
                    pruned_circuit,
                    observable,
                    pruned_bindings,
                    probes_count=self.default_n_probes,
                    seed_val=seed_val,
                    need_expectation=True,
                )
                if not diag_pruned.barren_plateau_detected:
                    healed_circuit = pruned_circuit
                    healed_bindings = pruned_bindings
                    diag_after = diag_pruned
                    exp_after = exp_pruned
                    applied = "lightcone_prune"
                    tol_semantics = 1e-11
                else:
                    active_qubits = _observable_support(observable)
                    healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                        num_qubits,
                        active_qubits,
                        observable,
                        exp_before,
                        seed_val,
                    )
                    applied = "lightcone_prune+identity_block"
                    tol_semantics = 1e-8
            elif not diag_before.barren_plateau_detected:
                healed_circuit = circuit
                healed_bindings = dict(orig_bindings)
                diag_after = diag_before
                exp_after = exp_before
                applied = "none"
                tol_semantics = 1e-11
            else:
                active_qubits = _observable_support(observable)
                healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                    num_qubits,
                    active_qubits,
                    observable,
                    exp_before,
                    seed_val,
                )
                applied = "identity_block"
                tol_semantics = 1e-8

        if diag_after is None or exp_after is None:
            diag_after, exp_after, _ = self._diagnose_internal(
                healed_circuit,
                observable,
                healed_bindings,
                probes_count=self.default_n_probes,
                seed_val=seed_val,
                need_expectation=True,
            )

        exp_error = float(abs(exp_after - exp_before))
        gates_after = diag_after.num_operations
        gates_pruned = max(0, gates_before - gates_after)
        grad_var_ratio = float(
            diag_after.local_grad_variance / max(diag_before.local_grad_variance, 1e-15)
        )
        risk_reduction = float(diag_before.barren_plateau_risk - diag_after.barren_plateau_risk)

        return HealingReport(
            original_circuit=circuit,
            healed_circuit=healed_circuit,
            original_params=dict(orig_bindings),
            healed_params=dict(healed_bindings),
            requested_strategy=chosen,
            strategy_applied=applied,
            diagnosis_before=diag_before,
            diagnosis_after=diag_after,
            expectation_before=exp_before,
            expectation_after=exp_after,
            expectation_error=exp_error,
            gates_before=gates_before,
            gates_after=gates_after,
            gates_pruned=gates_pruned,
            grad_variance_ratio=grad_var_ratio,
            risk_reduction=risk_reduction,
            semantics_preserved=exp_error < tol_semantics,
        )
