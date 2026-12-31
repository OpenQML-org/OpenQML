"""Quantum inverse-design metacompiler, Ehrenfest Hamiltonian discovery, and GRAPE optimal control.

Uses NumPy and the native OpenQML circuit IR. GRAPE loads SciPy when optimizing pulses.

Core components:
  1. ``QuantumHamiltonianDiscovery``:
     Uses the exact quantum Ehrenfest dynamical identity

         d/dt <O_a>(t) = i <[H, O_a]>(t) = sum_m c_m * i <[P_m, O_a]>(t)

     over multiple initial probe states and observables (from either exact
     expectation time derivatives or finite-difference time-series snapshots)
     to assemble the Ehrenfest linear regression design matrix and recover
     the sparse Pauli expansion coefficients ``c_m`` via least squares and
     L1-regularized ISTA/FISTA (with optional support-debiasing OLS refit).
     Supports direct export to OpenQML native ``Hamiltonian`` (PauliSum).
  2. ``InverseCircuitDesigner``:
     Compiles a target or discovered Hamiltonian and evolution time ``t``
     into a compact second-order Suzuki-Trotter OpenQML ``Circuit`` (with
     native 1-qubit/2-qubit Pauli rotations and symmetric boundary/midpoint
     gate merging), and verifies state fidelity against the exact matrix
     exponential ``exp(-i H t)|psi_0>`` across increasing Trotter step counts.
  3. ``GRAPEOptimizer``:
     Gradient Ascent Pulse Engineering (GRAPE) for unitary gate synthesis and
     state-to-state quantum optimal control, combining closed-form SU(2)
     Rodrigues propagation/derivatives for single-qubit systems, batched
     Hermitian eigendecomposition with Daleckii-Krein analytical Frechet
     derivatives for multi-qubit systems, and single-pass forward-backward
     propagation with preallocated workspace buffers.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
from ..errors import ResourceError, ValidationError, _require_choice
from ..sim.dense import statevector as dense_statevector
from .core import Circuit, CircuitBuilder, _require_circuit, integer
from .observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from .parameters import real

__all__ = (
    "DiscoveredHamiltonian",
    "GRAPEOptimizer",
    "GRAPEResult",
    "InverseCircuitDesigner",
    "InverseDesignReport",
    "TrotterPlan",
    "QuantumHamiltonianDiscovery",
    "batched_frechet_derivatives",
    "batched_unitary_propagators",
)

_SOLVERS = ("ista_lsq", "ista", "lstsq")

_SINGLE_PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}

# Multiplication table: (p, q) -> (phase_power_of_i, result_char)
# where i**0 = 1, i**1 = +i, i**2 = -1, i**3 = -i.
_PAULI_MUL: dict[tuple[str, str], tuple[int, str]] = {
    ("I", "I"): (0, "I"),
    ("I", "X"): (0, "X"),
    ("I", "Y"): (0, "Y"),
    ("I", "Z"): (0, "Z"),
    ("X", "I"): (0, "X"),
    ("Y", "I"): (0, "Y"),
    ("Z", "I"): (0, "Z"),
    ("X", "X"): (0, "I"),
    ("Y", "Y"): (0, "I"),
    ("Z", "Z"): (0, "I"),
    ("X", "Y"): (1, "Z"),
    ("Y", "Z"): (1, "X"),
    ("Z", "X"): (1, "Y"),
    ("Y", "X"): (3, "Z"),
    ("Z", "Y"): (3, "X"),
    ("X", "Z"): (3, "Y"),
}

_PHASE_POWERS = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)


def _validate_pauli_word(word: str, num_qubits: int | None = None, name: str = "pauli") -> str:
    if not isinstance(word, str) or not word or set(word) - set("IXYZ"):
        raise ValidationError(f"{name} must be a non-empty string over I, X, Y, Z; got {word!r}.")
    if num_qubits is not None and len(word) != num_qubits:
        raise ValidationError(
            f"{name} width ({len(word)}) does not match num_qubits ({num_qubits})."
        )
    return word


def _pauli_weight(word: str) -> int:
    return sum(1 for ch in word if ch != "I")


def _generate_pauli_basis(
    num_qubits: int,
    max_weight: int | None = None,
    *,
    include_identity: bool = False,
) -> tuple[str, ...]:
    """Generate canonical Pauli strings up to ``max_weight``."""
    width = integer(num_qubits, "num_qubits", 1)
    mw = width if max_weight is None else integer(max_weight, "max_weight", 1)
    mw = min(mw, width)
    basis: list[str] = []
    if include_identity:
        basis.append("I" * width)
    for weight in range(1, mw + 1):
        for sites in itertools.combinations(range(width), weight):
            for labels in itertools.product(("X", "Y", "Z"), repeat=weight):
                chars = ["I"] * width
                for site, label in zip(sites, labels, strict=False):
                    chars[site] = label
                basis.append("".join(chars))
    return tuple(basis)


def _pauli_commutator_i(p_word: str, q_word: str) -> tuple[float, str] | None:
    """Compute ``i * [P, Q]`` algebraically for equal-width Pauli strings.

    Returns ``(factor, result_word)`` with ``factor in (-2.0, +2.0)`` when
    ``P`` and ``Q`` anti-commute, or ``None`` when they commute.
    """
    phase_mod4 = 0
    out_chars: list[str] = []
    for p_ch, q_ch in zip(p_word, q_word, strict=False):
        dp, res = _PAULI_MUL[(p_ch, q_ch)]
        phase_mod4 = (phase_mod4 + dp) & 3
        out_chars.append(res)
    if phase_mod4 in (0, 2):
        # P and Q commute -> [P, Q] = 0
        return None
    # P and Q anti-commute: [P, Q] = 2 P Q = 2 * (i**phase_mod4) * R
    # Multiply by i -> i * [P, Q] = 2 * (i**(phase_mod4 + 1)) * R
    # phase_mod4 == 1 (+i) -> i * (+i) = -1 -> factor = -2.0
    # phase_mod4 == 3 (-i) -> i * (-i) = +1 -> factor = +2.0
    factor = -2.0 if phase_mod4 == 1 else 2.0
    return factor, "".join(out_chars)


def _pauli_string_matrix(word: str) -> np.ndarray:
    """Construct the exact 2^n x 2^n matrix for a Pauli string in q0..q_{n-1} order."""
    mat = _SINGLE_PAULI_MATS[word[0]]
    for ch in word[1:]:
        mat = np.kron(mat, _SINGLE_PAULI_MATS[ch])
    return mat


def _parity_array(indices: np.ndarray) -> np.ndarray:
    """Return bit parity (0 or 1) for each non-negative integer in ``indices``."""
    x = indices.copy()
    shift = 1
    max_val = int(x.max()) if x.size else 0
    while (max_val >> shift) > 0:
        x ^= x >> shift
        shift <<= 1
    return x & 1


def _pauli_action_tables(
    word: str,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    return get_compute_kernel()._execution_plan(
        "inverse-design-pauli-action", (word,), lambda: _build_pauli_action_tables(word)
    )


def _build_pauli_action_tables(
    word: str,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Return precomputed permutation and phase tables for a Pauli string.

    Returns ``(x_mask, y_mod4, perm_idx, col_phases, hi_idx, lo_idx, half_signs)``:
    - ``(P |psi>)_j = col_phases[j] * psi[perm_idx[j]]``
    - For ``x_mask == 0``, ``hi_idx`` and ``lo_idx`` are ``None`` and ``half_signs``
      has shape ``(2^n,)`` containing the real diagonal eigenvalues ``(+/- 1)``.
    - For ``x_mask != 0``, ``hi_idx < lo_idx = hi_idx ^ x_mask`` partition the
      off-diagonal pairs and ``half_signs`` has shape ``(2^(n-1),)`` with factor 2
      already folded in for fast real-valued expectation evaluation.
    """
    n = len(word)
    check_qubit_memory_budget(n, itemsize=96, label="Inverse-design Pauli tables")
    dim = 1 << n
    x_mask = 0
    z_mask = 0
    y_count = 0
    for q, ch in enumerate(word):
        bit = 1 << (n - 1 - q)
        if ch == "X":
            x_mask |= bit
        elif ch == "Y":
            x_mask |= bit
            z_mask |= bit
            y_count += 1
        elif ch == "Z":
            z_mask |= bit
        elif ch != "I":
            raise ValidationError(f"Invalid Pauli label {ch!r}.")

    y_mod4 = y_count & 3
    idx = np.arange(dim, dtype=np.intp)
    perm_idx = idx ^ x_mask
    if z_mask:
        signs = np.where(_parity_array(perm_idx & z_mask), -1.0, 1.0)
    else:
        signs = np.ones(dim, dtype=np.float64)

    col_phases = _PHASE_POWERS[y_mod4] * signs

    if x_mask == 0:
        perm_idx.setflags(write=False)
        col_phases.setflags(write=False)
        signs.setflags(write=False)
        return x_mask, y_mod4, perm_idx, col_phases, None, None, signs

    hi_mask = idx < perm_idx
    hi_idx = idx[hi_mask]
    lo_idx = perm_idx[hi_mask]
    if y_mod4 == 0:
        half_signs = 2.0 * signs[hi_mask]
    elif y_mod4 == 2:
        half_signs = -2.0 * signs[hi_mask]
    elif y_mod4 == 1:
        half_signs = -2.0 * signs[hi_mask]
    else:  # y_mod4 == 3
        half_signs = 2.0 * signs[hi_mask]

    perm_idx.setflags(write=False)
    col_phases.setflags(write=False)
    hi_idx.setflags(write=False)
    lo_idx.setflags(write=False)
    half_signs.setflags(write=False)
    return x_mask, y_mod4, perm_idx, col_phases, hi_idx, lo_idx, half_signs


def _apply_pauli_string(state: np.ndarray, word: str) -> np.ndarray:
    """Apply a Pauli string to a statevector (or batch of statevectors) in O(2^n)."""
    arr = np.asarray(state, dtype=np.complex128)
    x_mask, _, perm_idx, col_phases, _, _, _ = _pauli_action_tables(word)
    if x_mask == 0:
        return arr * col_phases
    return arr[..., perm_idx] * col_phases


def _pauli_expectation_batch(states: np.ndarray, word: str) -> np.ndarray:
    """Return real <psi|P|psi> for a batch of statevectors of shape (..., 2^n)."""
    arr = np.asarray(states, dtype=np.complex128)
    x_mask, y_mod4, _, _, hi_idx, lo_idx, half_signs = _pauli_action_tables(word)
    batch_shape = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1])
    re = flat.real
    im = flat.imag
    if x_mask == 0:
        probs = re * re + im * im
        out = probs @ half_signs
    elif (y_mod4 & 1) == 0:
        assert hi_idx is not None and lo_idx is not None
        prod = re[:, hi_idx] * re[:, lo_idx] + im[:, hi_idx] * im[:, lo_idx]
        out = prod @ half_signs
    else:
        assert hi_idx is not None and lo_idx is not None
        prod = re[:, hi_idx] * im[:, lo_idx] - im[:, hi_idx] * re[:, lo_idx]
        out = prod @ half_signs
    return out.reshape(batch_shape)


def _pauli_expectations_multi(
    states_flat: np.ndarray,
    words: Sequence[str],
) -> dict[str, np.ndarray]:
    """Compute <psi|P|psi> for many Pauli words on a shared 2D batch ``(S, 2^n)``."""
    re = np.ascontiguousarray(states_flat.real)
    im = np.ascontiguousarray(states_flat.imag)
    probs: np.ndarray | None = None
    diag_words: list[str] = []
    diag_signs: list[np.ndarray] = []
    results: dict[str, np.ndarray] = {}

    for word in words:
        if word in results:
            continue
        x_mask, y_mod4, _, _, hi_idx, lo_idx, half_signs = _pauli_action_tables(word)
        if x_mask == 0:
            diag_words.append(word)
            diag_signs.append(half_signs)
        elif (y_mod4 & 1) == 0:
            assert hi_idx is not None and lo_idx is not None
            prod = re[:, hi_idx] * re[:, lo_idx] + im[:, hi_idx] * im[:, lo_idx]
            results[word] = prod @ half_signs
        else:
            assert hi_idx is not None and lo_idx is not None
            prod = re[:, hi_idx] * im[:, lo_idx] - im[:, hi_idx] * re[:, lo_idx]
            results[word] = prod @ half_signs

    if diag_words:
        probs = re * re + im * im
        signs_mat = np.column_stack(diag_signs)
        diag_vals = probs @ signs_mat
        for idx, word in enumerate(diag_words):
            results[word] = diag_vals[:, idx]

    return results


def _extract_hamiltonian_terms(
    hamiltonian: Any,
    *,
    coeff_tol: float = 0.0,
) -> tuple[int, dict[str, float]]:
    """Normalize a Hamiltonian-like object into ``(num_qubits, {pauli_word: coeff})``."""
    tol = float(real(coeff_tol))
    if tol < 0.0:
        raise ValidationError(f"coeff_tol must be >= 0; got {tol}.")
    if isinstance(hamiltonian, DiscoveredHamiltonian):
        width = hamiltonian.num_qubits
        raw_items = list(hamiltonian.coefficients.items())
    elif isinstance(hamiltonian, (Hamiltonian, SparseHamiltonian, PauliString, SparsePauliString)):
        terms = _pauli_terms(hamiltonian)
        if not terms:
            raise ValidationError("Hamiltonian must contain at least one Pauli term.")
        first = terms[0]
        width = first.num_qubits if isinstance(first, SparsePauliString) else len(first.paulis)
        raw_items = [(_dense_word(term), float(real(term.coefficient))) for term in terms]
    elif isinstance(hamiltonian, Mapping):
        if not hamiltonian:
            raise ValidationError("Hamiltonian mapping cannot be empty.")
        raw_items = []
        width = None
        for key, val in hamiltonian.items():
            key_str = key.paulis if isinstance(key, PauliString) else key
            word = _validate_pauli_word(key_str, width, name="pauli key")
            width = len(word)
            raw_items.append((word, float(real(val))))
        assert width is not None
    else:
        raise ValidationError(
            "hamiltonian must be a DiscoveredHamiltonian, Hamiltonian, SparseHamiltonian, "
            "PauliString, SparsePauliString, or Mapping[str, float]; "
            f"got {type(hamiltonian).__name__}."
        )

    merged: dict[str, float] = {}
    for word, coeff in raw_items:
        w = _validate_pauli_word(word, width, name="pauli term")
        merged[w] = merged.get(w, 0.0) + float(real(coeff))

    filtered = {w: c for w, c in merged.items() if abs(c) > tol}
    return width, filtered


def _hamiltonian_to_matrix(hamiltonian: Any) -> tuple[int, np.ndarray]:
    """Convert any supported Hamiltonian representation to a dense Hermitian matrix."""
    num_qubits, terms = _extract_hamiltonian_terms(hamiltonian, coeff_tol=0.0)
    dim = 1 << num_qubits
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for word, coeff in terms.items():
        if coeff != 0.0:
            mat += coeff * _pauli_string_matrix(word)
    # Enforce exact Hermiticity against floating-point roundoff.
    mat = 0.5 * (mat + mat.conj().T)
    return num_qubits, mat


def _coerce_hermitian_matrix(
    hamiltonian: Any, expected_dim: int | None = None, name: str = "hamiltonian"
) -> np.ndarray:
    """Convert either a dense Hermitian ndarray or an OpenQML Hamiltonian into a dense Hermitian
    matrix.
    """
    if isinstance(
        hamiltonian,
        (
            DiscoveredHamiltonian,
            Hamiltonian,
            SparseHamiltonian,
            PauliString,
            SparsePauliString,
            Mapping,
        ),
    ):
        _, mat = _hamiltonian_to_matrix(hamiltonian)
    else:
        raw = np.asarray(hamiltonian)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            raise ValidationError(f"{name} must contain numeric values, not {raw.dtype}.")
        mat = np.asarray(raw, dtype=np.complex128)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
            raise ValidationError(
                f"{name} must be a square matrix of size >= 2; got shape {mat.shape}."
            )
        if not np.all(np.isfinite(mat)):
            raise ValidationError(f"{name} contains non-finite values.")
        if not np.allclose(mat, mat.conj().T, atol=1e-10):
            raise ValidationError(f"{name} must be Hermitian.")
        mat = 0.5 * (mat + mat.conj().T)
    if expected_dim is not None and mat.shape != (expected_dim, expected_dim):
        raise ValidationError(
            f"{name} shape {mat.shape} does not match expected ({expected_dim}, {expected_dim})."
        )
    return np.ascontiguousarray(mat, dtype=np.complex128)


def _normalize_statevector(state: np.ndarray, num_qubits: int, name: str = "state") -> np.ndarray:
    raw = np.asarray(state)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValidationError(f"{name} must contain numeric values, not {raw.dtype}.")
    try:
        arr = np.asarray(raw, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be convertible to a 1D complex vector.") from exc
    dim = 1 << num_qubits
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise ValidationError(
            f"{name} must be a 1D complex vector of length {dim}; got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains non-finite values.")
    max_abs = float(np.max(np.abs(arr)))
    if max_abs <= 1e-15:
        raise ValidationError(f"{name} has near-zero norm ({max_abs}).")
    scaled = arr / max_abs
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValidationError(f"{name} has invalid norm ({norm}).")
    return scaled / norm


def _normalize_statevectors_batch(
    states: np.ndarray,
    dim: int,
    name: str = "state",
) -> np.ndarray:
    """Vectorized overflow/underflow-safe normalization for a 2D batch ``(S, dim)``."""
    if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != dim:
        raise ValidationError(f"{name} must have shape (S >= 1, {dim}); got {states.shape}.")
    if not np.all(np.isfinite(states)):
        raise ValidationError(f"{name} contains non-finite values.")
    max_abs = np.max(np.abs(states), axis=1)
    bad = max_abs <= 1e-15
    if np.any(bad):
        bad_val = float(max_abs[np.argmax(bad)])
        raise ValidationError(f"{name} has near-zero norm ({bad_val}).")
    scaled = states / max_abs[:, None]
    norms = np.linalg.norm(scaled, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValidationError(f"{name} has invalid norm.")
    return np.ascontiguousarray(scaled / norms[:, None], dtype=np.complex128)


def _sinc_unnormalized(x: np.ndarray) -> np.ndarray:
    """Compute ``sin(x) / x`` accurately across all ``x``, including ``x -> 0``."""
    ax = np.abs(x)
    small = ax < 1e-3
    x_safe = np.where(small, 1.0, x)
    x2 = x * x
    taylor = 1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0))
    return np.where(small, taylor, np.sin(x_safe) / x_safe)


def _dsinc_div_x(x: np.ndarray) -> np.ndarray:
    """Compute ``(x * cos(x) - sin(x)) / x**3`` accurately across all ``x``."""
    ax = np.abs(x)
    small = ax < 1e-3
    x_safe = np.where(small, 1.0, x)
    x2 = x * x
    taylor = -1.0 / 3.0 + x2 * (1.0 / 30.0 - x2 * (1.0 / 840.0))
    return np.where(
        small, taylor, (x_safe * np.cos(x_safe) - np.sin(x_safe)) / (x_safe * x_safe * x_safe)
    )


def _su2_decompose_hermitian(h_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``(T, 2, 2)`` Hermitian matrices into ``(h0, h_vec)`` with ``H = h0 I + h_vec .
    sigma``.
    """
    h00 = h_batch[:, 0, 0].real
    h11 = h_batch[:, 1, 1].real
    h01 = h_batch[:, 0, 1]
    h0 = 0.5 * (h00 + h11)
    hx = h01.real
    hy = -h01.imag
    hz = 0.5 * (h00 - h11)
    return h0, np.stack((hx, hy, hz), axis=-1)


def _su2_rodrigues_from_pauli(
    phi: np.ndarray,
    a: np.ndarray,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``U = exp(-i (phi I + a . sigma))`` for batched 1-qubit slices.

    Returns ``(U, exp_neg_i_phi, theta, cos_theta, s1)`` where ``s1 = sin(theta) / theta``.
    """
    theta = np.sqrt(a[:, 0] * a[:, 0] + a[:, 1] * a[:, 1] + a[:, 2] * a[:, 2])
    cos_t = np.cos(theta)
    s1 = _sinc_unnormalized(theta)
    exp_phi = np.exp(-1.0j * phi)

    t_count = phi.shape[0]
    u = np.empty((t_count, 2, 2), dtype=np.complex128) if out is None else out
    # W = cos(theta) I - i s1 (a . sigma)
    # W_00 = cos_t - i s1 az, W_11 = cos_t + i s1 az
    # W_01 = -i s1 (ax - i ay) = -s1 ay - i s1 ax
    # W_10 = -i s1 (ax + i ay) =  s1 ay - i s1 ax
    s1_ax = s1 * a[:, 0]
    s1_ay = s1 * a[:, 1]
    s1_az = s1 * a[:, 2]

    u[:, 0, 0] = exp_phi * (cos_t - 1.0j * s1_az)
    u[:, 1, 1] = exp_phi * (cos_t + 1.0j * s1_az)
    u[:, 0, 1] = exp_phi * (-s1_ay - 1.0j * s1_ax)
    u[:, 1, 0] = exp_phi * (s1_ay - 1.0j * s1_ax)
    return u, exp_phi, theta, cos_t, s1


def batched_unitary_propagators(
    h_batch: np.ndarray,
    dt: float,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ``exp(-i * dt * H_k)`` for a batch of Hermitian matrices ``(T, d, d)``.

    Uses exact closed-form SU(2) Rodrigues evaluation for 2x2 matrices and
    batched Hermitian eigendecomposition (``np.linalg.eigh``) for ``d >= 4``.
    """
    dt_f = float(real(dt))
    arr = np.asarray(h_batch, dtype=np.complex128)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[1] < 2:
        raise ValidationError(f"h_batch must have shape (T, d, d) with d >= 2; got {arr.shape}.")
    d = arr.shape[1]
    if d == 2:
        h0, h_vec = _su2_decompose_hermitian(arr)
        u, _, _, _, _ = _su2_rodrigues_from_pauli(dt_f * h0, dt_f * h_vec, out=out)
        return u

    eigvals, eigvecs = np.linalg.eigh(arr)
    phases = np.exp(-1.0j * dt_f * eigvals)
    scaled = eigvecs * phases[:, None, :]
    v_dag = eigvecs.conj().swapaxes(-1, -2)
    if out is not None:
        np.matmul(scaled, v_dag, out=out)
        return out
    return np.matmul(scaled, v_dag)


def _daleckii_krein_kernel(eigvals: np.ndarray, dt: float) -> np.ndarray:
    """Compute exact Daleckii-Krein matrix ``-i * dt * K_{pq}`` of shape ``(T, d, d)``.

    Uses the cancellation-free identity
        (exp(-i dt l_p) - exp(-i dt l_q)) / (-i dt (l_p - l_q))
            = exp(-i dt (l_p + l_q) / 2) * sinc_u(dt (l_p - l_q) / 2)
    """
    half_sum = 0.5 * dt * (eigvals[:, :, None] + eigvals[:, None, :])
    half_diff = 0.5 * dt * (eigvals[:, :, None] - eigvals[:, None, :])
    return (-1.0j * dt) * np.exp(-1.0j * half_sum) * _sinc_unnormalized(half_diff)


def batched_frechet_derivatives(
    h_batch: np.ndarray,
    control_hamiltonians: Sequence[np.ndarray] | np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute batched propagators ``U_k = exp(-i dt H_k)`` and exact Frechet derivatives.

    Parameters
    ----------
    h_batch : ndarray of shape (T, d, d)
        Hermitian time-slice Hamiltonians.
    control_hamiltonians : ndarray of shape (M, d, d) or sequence of (d, d) arrays
        Hermitian control operators ``H_m``.
    dt : float
        Slice duration.

    Returns
    -------
    tuple[ndarray, ndarray]
        ``(U_batch, dU_batch)`` with shapes ``(T, d, d)`` and ``(T, M, d, d)`` where
        ``dU_batch[k, m] = D exp(-i dt H_k)[-i dt H_m]``.
    """
    dt_f = float(real(dt))
    arr = np.asarray(h_batch, dtype=np.complex128)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[1] < 2:
        raise ValidationError(f"h_batch must have shape (T, d, d) with d >= 2; got {arr.shape}.")
    hc = np.asarray(control_hamiltonians, dtype=np.complex128)
    if hc.ndim == 2:
        hc = hc[None, :, :]
    d = arr.shape[1]
    if hc.ndim != 3 or hc.shape[1:] != (d, d) or hc.shape[0] < 1:
        raise ValidationError(
            f"control_hamiltonians must have shape (M >= 1, {d}, {d}); got {hc.shape}."
        )

    t_count = arr.shape[0]
    m_count = hc.shape[0]

    if d == 2:
        h0, h_vec = _su2_decompose_hermitian(arr)
        phi = dt_f * h0
        a = dt_f * h_vec
        u, exp_phi, theta, _, s1 = _su2_rodrigues_from_pauli(phi, a)
        s2 = _dsinc_div_x(theta)

        c0, c_vec = _su2_decompose_hermitian(hc)
        dphi = dt_f * c0  # (M,)
        b = dt_f * c_vec  # (M, 3)

        # dot[k, m] = a_k . b_m
        dot = a @ b.T  # (T, M)
        c_i = -s1[:, None] * dot  # scalar coeff of I
        coeff_a = s2[:, None] * dot  # (T, M)
        # vector part v[k, m, j] = coeff_a[k, m] * a[k, j] + s1[k] * b[m, j]
        vx = coeff_a * a[:, 0:1] + s1[:, None] * b[None, :, 0]
        vy = coeff_a * a[:, 1:2] + s1[:, None] * b[None, :, 1]
        vz = coeff_a * a[:, 2:3] + s1[:, None] * b[None, :, 2]

        du = np.empty((t_count, m_count, 2, 2), dtype=np.complex128)
        ep = exp_phi[:, None]
        du[:, :, 0, 0] = ep * (c_i - 1.0j * vz)
        du[:, :, 1, 1] = ep * (c_i + 1.0j * vz)
        du[:, :, 0, 1] = ep * (-vy - 1.0j * vx)
        du[:, :, 1, 0] = ep * (vy - 1.0j * vx)
        if np.any(dphi != 0.0):
            du += (-1.0j * dphi[None, :, None, None]) * u[:, None, :, :]
        return u, du

    eigvals, eigvecs = np.linalg.eigh(arr)
    v_dag = eigvecs.conj().swapaxes(-1, -2)
    phases = np.exp(-1.0j * dt_f * eigvals)
    u = np.matmul(eigvecs * phases[:, None, :], v_dag)

    k_tilde = _daleckii_krein_kernel(eigvals, dt_f)  # (T, d, d)
    # Transform all controls into eigenbasis: V_dag @ H_c @ V -> (T, M, d, d)
    hc_eig = np.matmul(np.matmul(v_dag[:, None, :, :], hc[None, :, :, :]), eigvecs[:, None, :, :])
    du_eig = k_tilde[:, None, :, :] * hc_eig
    du = np.matmul(np.matmul(eigvecs[:, None, :, :], du_eig), v_dag[:, None, :, :])
    return u, du


def _exact_evolve_matrix(
    h_matrix: np.ndarray,
    initial_states: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Compute exact exp(-i H t)|psi> via closed-form SU(2) (1q) or pure-NumPy eigh.

    Parameters
    ----------
    h_matrix : ndarray of shape (D, D)
        Hermitian Hamiltonian matrix.
    initial_states : ndarray of shape (S, D) or (D,)
        Normalized initial statevector(s).
    times : ndarray of shape (T,) or scalar
        Evolution time(s).

    Returns
    -------
    ndarray
        If ``initial_states`` is 1D and ``times`` is scalar: shape ``(D,)``.
        If ``initial_states`` is 1D and ``times`` is 1D: shape ``(T, D)``.
        If ``initial_states`` is 2D and ``times`` is 1D: shape ``(S, T, D)``.
    """
    scalar_time = np.ndim(times) == 0
    t_arr = np.atleast_1d(np.asarray(times, dtype=np.float64))
    single_state = initial_states.ndim == 1
    psi0 = np.atleast_2d(np.asarray(initial_states, dtype=np.complex128))

    if h_matrix.shape == (2, 2):
        h00 = float(h_matrix[0, 0].real)
        h11 = float(h_matrix[1, 1].real)
        h01 = complex(h_matrix[0, 1])
        h0 = 0.5 * (h00 + h11)
        h_vec = np.array([h01.real, -h01.imag, 0.5 * (h00 - h11)], dtype=np.float64)
        phi = t_arr * h0
        a = t_arr[:, None] * h_vec[None, :]
        u_all, _, _, _, _ = _su2_rodrigues_from_pauli(phi, a)  # (T, 2, 2)
        evolved = np.einsum("tij,sj->sti", u_all, psi0)
    else:
        eigvals, eigvecs = np.linalg.eigh(h_matrix)
        # Project initial states into eigenbasis: coeffs[s, k] = <v_k | psi0_s>
        coeffs = psi0 @ np.conj(eigvecs)  # (S, D)
        # Phase factors: phases[t, k] = exp(-i E_k t)
        phases = np.exp(-1.0j * np.outer(t_arr, eigvals))  # (T, D)
        # Evolved in eigenbasis: (S, T, D)
        evolved_eig = coeffs[:, None, :] * phases[None, :, :]
        # Transform back: psi(s, t) = V @ evolved_eig(s, t)
        evolved = np.matmul(evolved_eig, eigvecs.T)

    if single_state and scalar_time:
        return evolved[0, 0]
    if single_state:
        return evolved[0]
    if scalar_time:
        return evolved[:, 0, :]
    return evolved


def _finite_difference_derivative(
    values: np.ndarray,
    times: np.ndarray,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Compute time derivative d(values)/dt along ``axis`` with high-order accuracy.

    Uses 4th-order stencils (central interior + 4th-order one-sided boundaries)
    for uniformly spaced grids with at least 5 time points, and 2nd-order
    ``np.gradient(..., edge_order=2)`` for shorter or non-uniform grids.
    """
    raw_t = np.asarray(times)
    if (
        raw_t.dtype == np.bool_
        or np.iscomplexobj(raw_t)
        or not np.issubdtype(raw_t.dtype, np.number)
    ):
        raise ValidationError(f"times must contain real numeric values; got dtype {raw_t.dtype}.")
    t = np.asarray(raw_t, dtype=np.float64)
    if t.ndim != 1 or t.shape[0] < 2:
        raise ValidationError("times must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(t)):
        raise ValidationError("times contains non-finite values.")
    dt_vec = np.diff(t)
    if np.any(dt_vec <= 0.0):
        raise ValidationError("times must be strictly increasing.")

    raw_vals = np.asarray(values)
    if (
        raw_vals.dtype == np.bool_
        or np.iscomplexobj(raw_vals)
        or not np.issubdtype(raw_vals.dtype, np.number)
    ):
        raise ValidationError("values must be real-valued.")
    vals = np.asarray(raw_vals, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValidationError("values contains non-finite values.")

    n_t = t.shape[0]
    if vals.ndim < 1:
        raise ValidationError(f"Time axis length mismatch: values has 0 steps, times has {n_t}.")
    ax = axis % vals.ndim
    if vals.shape[ax] != n_t:
        raise ValidationError(
            f"Time axis length mismatch: values has {vals.shape[ax]} steps, times has {n_t}."
        )

    if ax != 0:
        vals_moved = np.moveaxis(vals, ax, 0)
    else:
        vals_moved = vals

    if n_t == 2:
        slope = (vals_moved[1] - vals_moved[0]) / dt_vec[0]
        deriv = np.stack([slope, slope], axis=0)
    else:
        is_uniform = bool(np.allclose(dt_vec, dt_vec[0], rtol=1e-7, atol=0.0))
        if is_uniform and n_t >= 5:
            dt = float(np.mean(dt_vec))
            deriv = np.empty_like(vals_moved, dtype=np.float64)
            inv_12dt = 1.0 / (12.0 * dt)
            # 4th-order central differences for interior points 2 .. n_t - 3
            deriv[2:-2] = (
                -vals_moved[4:] + 8.0 * vals_moved[3:-1] - 8.0 * vals_moved[1:-3] + vals_moved[:-4]
            ) * inv_12dt
            # 4th-order one-sided stencils at boundaries
            deriv[0] = (
                -25.0 * vals_moved[0]
                + 48.0 * vals_moved[1]
                - 36.0 * vals_moved[2]
                + 16.0 * vals_moved[3]
                - 3.0 * vals_moved[4]
            ) * inv_12dt
            deriv[1] = (
                -3.0 * vals_moved[0]
                - 10.0 * vals_moved[1]
                + 18.0 * vals_moved[2]
                - 6.0 * vals_moved[3]
                + vals_moved[4]
            ) * inv_12dt
            deriv[-2] = (
                -vals_moved[-5]
                + 6.0 * vals_moved[-4]
                - 18.0 * vals_moved[-3]
                + 10.0 * vals_moved[-2]
                + 3.0 * vals_moved[-1]
            ) * inv_12dt
            deriv[-1] = (
                3.0 * vals_moved[-5]
                - 16.0 * vals_moved[-4]
                + 36.0 * vals_moved[-3]
                - 48.0 * vals_moved[-2]
                + 25.0 * vals_moved[-1]
            ) * inv_12dt
        else:
            deriv = np.gradient(vals_moved, t, axis=0, edge_order=2)

    if ax != 0:
        return np.moveaxis(deriv, 0, ax)
    return deriv


def _soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)


def _safe_l2_norm(vec: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm for arbitrarily scaled vectors."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        return float("inf")
    return max_abs * float(np.linalg.norm(arr / max_abs))


def _solve_ista(
    design: np.ndarray,
    target: np.ndarray,
    *,
    l1_lambda: float,
    max_iter: int = 5000,
    tol: float = 1e-10,
    fista: bool = True,
) -> tuple[np.ndarray, int]:
    """Solve ``min_c (1 / (2N)) ||A c - b||_2^2 + l1_lambda ||c||_1`` via scale-invariant
    ISTA/FISTA with preallocated workspace buffers.
    """
    n_samples, n_features = design.shape
    if n_samples == 0 or n_features == 0:
        raise ValidationError("Design matrix must be non-empty.")

    t_scale = float(np.max(np.abs(target))) if target.size > 0 else 0.0
    if t_scale == 0.0:
        return np.zeros(n_features, dtype=np.float64), 0
    a_scale = float(np.max(np.abs(design))) if design.size > 0 else 0.0
    if a_scale == 0.0:
        return np.zeros(n_features, dtype=np.float64), 0

    design_s = design / a_scale
    target_s = target / t_scale
    lam_s = (float(l1_lambda) / t_scale) / a_scale

    gram = (design_s.T @ design_s) / float(n_samples)
    gram = np.ascontiguousarray(0.5 * (gram + gram.T), dtype=np.float64)
    rhs = np.ascontiguousarray((design_s.T @ target_s) / float(n_samples), dtype=np.float64)

    eigvals = np.linalg.eigvalsh(gram)
    lipschitz = float(max(eigvals[-1], 0.0))
    if lipschitz <= 1e-15:
        return np.zeros(n_features, dtype=np.float64), 0

    step = 1.0 / lipschitz
    alpha = step * lam_s

    c = np.zeros(n_features, dtype=np.float64)
    c_next = np.empty(n_features, dtype=np.float64)
    y = np.zeros(n_features, dtype=np.float64)
    grad = np.empty(n_features, dtype=np.float64)
    diff = np.empty(n_features, dtype=np.float64)
    tmp = np.empty(n_features, dtype=np.float64)
    t_k = 1.0
    iterations = 0
    tol2 = tol * tol

    for it in range(1, max_iter + 1):
        iterations = it
        np.dot(gram, y, out=grad)
        grad -= rhs
        # tmp = y - step * grad
        np.multiply(grad, -step, out=tmp)
        tmp += y
        # Soft-threshold into c_next
        np.abs(tmp, out=c_next)
        c_next -= alpha
        np.maximum(c_next, 0.0, out=c_next)
        np.copysign(c_next, tmp, out=c_next)

        np.subtract(c_next, c, out=diff)
        diff_norm2 = float(np.dot(diff, diff))
        ref_norm2 = max(1e-24, float(np.dot(c_next, c_next)))

        if fista:
            # Adaptive restart (O'Donoghue & Candes 2015) prevents momentum overshoot.
            np.subtract(y, c_next, out=tmp)
            if float(np.dot(tmp, diff)) > 0.0:
                t_k = 1.0
                np.copyto(y, c_next)
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
                momentum = (t_k - 1.0) / t_next
                np.multiply(diff, momentum, out=y)
                y += c_next
                t_k = t_next
        else:
            np.copyto(y, c_next)

        c, c_next = c_next, c
        if diff_norm2 <= tol2 * ref_norm2:
            break

    return c * (t_scale / a_scale), iterations


def _circuit_depth(circuit: Circuit) -> int:
    if not circuit.operations:
        return 0
    layers = [0] * circuit.num_qubits
    for op in circuit.operations:
        if not op.qubits:
            continue
        next_layer = max(layers[q] for q in op.qubits) + 1
        for q in op.qubits:
            layers[q] = next_layer
    return max(layers, default=0)


def _state_prep_unitary(state: np.ndarray) -> np.ndarray:
    """Construct an exact unitary U whose first column equals ``state`` (U|0...0> = state)."""
    psi = np.asarray(state, dtype=np.complex128).ravel()
    dim = psi.shape[0]
    phase = 1.0 + 0.0j if abs(psi[0]) == 0.0 else psi[0] / abs(psi[0])
    psi_tilde = np.conj(phase) * psi
    e0 = np.zeros(dim, dtype=np.complex128)
    e0[0] = 1.0
    v = e0 - psi_tilde
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-14:
        return phase * np.eye(dim, dtype=np.complex128)
    u = v / v_norm
    return phase * (np.eye(dim, dtype=np.complex128) - 2.0 * np.outer(u, np.conj(u)))


def _append_pauli_rotation(builder: CircuitBuilder, word: str, angle: float) -> None:
    """Append ``exp(-i * (angle / 2) * P)`` compactly to ``builder``.

    Uses native 1-qubit (``rx``, ``ry``, ``rz``) and 2-qubit (``rxx``, ``ryy``,
    ``rzz``) gates when possible, and falls back to basis-change + CNOT ladder
    + ``rz`` for mixed 2-body or >=3-body Pauli strings.
    """
    if angle == 0:
        return
    support = [(q, ch) for q, ch in enumerate(word) if ch != "I"]
    if not support:
        return

    if len(support) == 1:
        q, ch = support[0]
        if ch == "X":
            builder.rx(angle, q)
        elif ch == "Y":
            builder.ry(angle, q)
        else:
            builder.rz(angle, q)
        return

    if len(support) == 2 and support[0][1] == support[1][1]:
        (q0, ch), (q1, _) = support
        if ch == "X":
            builder.rxx(angle, q0, q1)
        elif ch == "Y":
            builder.ryy(angle, q0, q1)
        else:
            builder.rzz(angle, q0, q1)
        return

    # General Pauli string rotation: U^\dagger Rz(angle) U where U P U^\dagger = Z_target
    for q, ch in support:
        if ch == "X":
            builder.h(q)
        elif ch == "Y":
            builder.sdg(q)
            builder.h(q)

    qubits = [q for q, _ in support]
    for i in range(len(qubits) - 1):
        builder.cx(qubits[i], qubits[i + 1])

    builder.rz(angle, qubits[-1])

    for i in range(len(qubits) - 2, -1, -1):
        builder.cx(qubits[i], qubits[i + 1])

    for q, ch in support:
        if ch == "X":
            builder.h(q)
        elif ch == "Y":
            builder.h(q)
            builder.s(q)


@dataclass(frozen=True)
class DiscoveredHamiltonian:
    """Sparse Pauli Hamiltonian recovered by Ehrenfest dynamical inversion."""

    num_qubits: int
    coefficients: dict[str, float]
    basis: tuple[str, ...]
    raw_coefficients: np.ndarray
    active_terms: tuple[tuple[str, float], ...]
    residual_norm: float
    relative_residual: float
    design_matrix_rank: int
    design_matrix_condition: float
    solver: str
    l1_lambda: float
    iterations: int

    def to_pauli_sum(self, *, tol: float = 0.0) -> Hamiltonian:
        """Export recovered sparse Hamiltonian as an OpenQML native ``Hamiltonian`` (PauliSum)."""
        terms = tuple(
            PauliString(word, float(coeff)) for word, coeff in self.active_terms if abs(coeff) > tol
        )
        if not terms:
            return Hamiltonian((PauliString("I" * self.num_qubits, 0.0),))
        return Hamiltonian(terms)

    def to_hamiltonian(self, *, tol: float = 0.0) -> Hamiltonian:
        """Alias for :meth:`to_pauli_sum`."""
        return self.to_pauli_sum(tol=tol)

    def to_matrix(self) -> np.ndarray:
        """Return the dense 2^n x 2^n Hermitian matrix representation."""
        _, mat = _hamiltonian_to_matrix(self)
        return mat

    def max_error_against(self, reference: Any) -> float:
        """Compute max |c_discovered - c_ref| over all non-identity Pauli terms."""
        ref_qubits, ref_terms = _extract_hamiltonian_terms(reference, coeff_tol=0.0)
        if ref_qubits != self.num_qubits:
            raise ValidationError(
                f"Reference width ({ref_qubits}) does not match discovered width ("
                f"{self.num_qubits})."
            )
        identity = "I" * self.num_qubits
        all_words = (set(self.coefficients.keys()) | set(ref_terms.keys())) - {identity}
        if not all_words:
            return 0.0
        return max(
            abs(self.coefficients.get(word, 0.0) - ref_terms.get(word, 0.0)) for word in all_words
        )


@dataclass(frozen=True)
class InverseDesignReport:
    """Compiled Suzuki-Trotter circuit and exact-dynamics verification report."""

    circuit: Circuit
    hamiltonian: Hamiltonian
    num_qubits: int
    evolution_time: float
    trotter_steps: int
    trotter_order: int
    fidelity: float
    infidelity: float
    state_l2_error: float
    gate_count: int
    two_qubit_gate_count: int
    circuit_depth: int
    step_fidelities: tuple[tuple[int, float], ...]
    is_monotonic: bool
    exact_state: np.ndarray
    compiled_state: np.ndarray


@dataclass(frozen=True)
class GRAPEResult:
    """Result of a GRAPE optimal-control pulse optimization."""

    pulses: np.ndarray
    fidelity: float
    infidelity: float
    final_unitary: np.ndarray
    final_state: np.ndarray | None
    num_iterations: int
    num_function_evals: int
    converged: bool
    message: str
    fidelity_history: tuple[float, ...]


class GRAPEOptimizer:
    """Gradient Ascent Pulse Engineering (GRAPE) optimal control engine.

    Synthesizes piecewise-constant control pulses ``u[k, m]`` for the
    time-dependent Hamiltonian

        H_k(u) = H_0 + sum_{m=0}^{M-1} u[k, m] H_m,   k = 0, ..., T - 1

    to maximize either unitary gate fidelity
    ``F = |Tr(U_target^dagger X_T)|^2 / d^2`` or state-transfer fidelity
    ``F = |<psi_target | X_T | psi_0>|^2``.
    """

    def __init__(
        self,
        drift_hamiltonian: Any,
        control_hamiltonians: Sequence[Any],
        *,
        num_steps: int,
        total_time: float,
        target_unitary: np.ndarray | None = None,
        initial_state: np.ndarray | None = None,
        target_state: np.ndarray | None = None,
        amplitude_bounds: tuple[float | None, float | None]
        | Sequence[tuple[float | None, float | None]]
        | None = None,
        l2_reg: float = 0.0,
        smoothness_reg: float = 0.0,
    ) -> None:
        self.num_steps = integer(num_steps, "num_steps", 1)
        self.total_time = float(real(total_time))
        if self.total_time <= 0.0:
            raise ValidationError(f"total_time must be > 0; got {self.total_time}.")
        self.dt = self.total_time / float(self.num_steps)

        self.l2_reg = float(real(l2_reg))
        if self.l2_reg < 0.0:
            raise ValidationError(f"l2_reg must be >= 0; got {self.l2_reg}.")
        self.smoothness_reg = float(real(smoothness_reg))
        if self.smoothness_reg < 0.0:
            raise ValidationError(f"smoothness_reg must be >= 0; got {self.smoothness_reg}.")

        self._h0 = _coerce_hermitian_matrix(drift_hamiltonian, name="drift_hamiltonian")
        self.dim = int(self._h0.shape[0])

        if isinstance(control_hamiltonians, (str, bytes, Mapping)) or not control_hamiltonians:
            raise ValidationError("control_hamiltonians must be a non-empty sequence.")
        hc_list = [
            _coerce_hermitian_matrix(hc, expected_dim=self.dim, name=f"control_hamiltonians[{idx}]")
            for idx, hc in enumerate(control_hamiltonians)
        ]
        self.num_controls = len(hc_list)
        self._hc = np.ascontiguousarray(np.stack(hc_list, axis=0), dtype=np.complex128)
        self._hc_flat = np.ascontiguousarray(
            self._hc.reshape(self.num_controls, self.dim * self.dim)
        )
        # hc_T_flat[i*d + j, m] = H_c[m, j, i] so Q.reshape(T, d*d) @ hc_T_flat == Tr(Q_k H_c[m])
        self._hc_T_flat = np.ascontiguousarray(
            self._hc.swapaxes(-1, -2).reshape(self.num_controls, self.dim * self.dim).T
        )

        # Resolve target mode: unitary gate synthesis vs state-to-state transfer
        has_unitary = target_unitary is not None
        has_states = initial_state is not None or target_state is not None
        if has_unitary and has_states:
            raise ValidationError(
                "Specify either target_unitary or (initial_state, target_state), not both."
            )
        if not has_unitary and not has_states:
            raise ValidationError(
                "Must specify either target_unitary or both initial_state and target_state."
            )

        if has_unitary:
            u_raw = np.asarray(target_unitary, dtype=np.complex128)
            if u_raw.shape != (self.dim, self.dim) or not np.all(np.isfinite(u_raw)):
                raise ValidationError(
                    f"target_unitary must be a finite ({self.dim}, {self.dim}) matrix."
                )
            if not np.allclose(u_raw.conj().T @ u_raw, np.eye(self.dim), atol=1e-8):
                raise ValidationError("target_unitary must be unitary.")
            self._mode = "unitary"
            self._target_unitary: np.ndarray | None = np.ascontiguousarray(u_raw)
            self._initial_state: np.ndarray | None = None
            self._target_state: np.ndarray | None = None
        else:
            if initial_state is None or target_state is None:
                raise ValidationError(
                    "Both initial_state and target_state must be provided for state transfer."
                )
            psi0 = np.asarray(initial_state, dtype=np.complex128).ravel()
            psi_t = np.asarray(target_state, dtype=np.complex128).ravel()
            if psi0.shape != (self.dim,) or psi_t.shape != (self.dim,):
                raise ValidationError(
                    f"initial_state and target_state must have length {self.dim}."
                )
            if not (np.all(np.isfinite(psi0)) and np.all(np.isfinite(psi_t))):
                raise ValidationError("initial_state and target_state must be finite.")
            n0 = float(np.linalg.norm(psi0))
            nt = float(np.linalg.norm(psi_t))
            if n0 <= 1e-15 or nt <= 1e-15:
                raise ValidationError("initial_state and target_state must have non-zero norm.")
            self._mode = "state"
            self._target_unitary = None
            self._initial_state = np.ascontiguousarray(psi0 / n0)
            self._target_state = np.ascontiguousarray(psi_t / nt)

        self._bounds = self._parse_bounds(amplitude_bounds)

        # Precompute SU(2) Pauli coordinates for d == 2 fast path
        if self.dim == 2:
            h0_tr, h0_v = _su2_decompose_hermitian(self._h0[None, :, :])
            self._h0_phi = float(self.dt * h0_tr[0])
            self._h0_a = np.ascontiguousarray(self.dt * h0_v[0], dtype=np.float64)
            hc_tr, hc_v = _su2_decompose_hermitian(self._hc)
            self._hc_dphi = np.ascontiguousarray(self.dt * hc_tr, dtype=np.float64)
            self._hc_has_trace = bool(np.any(self._hc_dphi != 0.0))
            self._hc_b = np.ascontiguousarray(self.dt * hc_v, dtype=np.float64)
            self._hc_b_T = np.ascontiguousarray(self._hc_b.T, dtype=np.float64)
        else:
            self._h0_phi = 0.0
            self._h0_a = np.empty(0, dtype=np.float64)
            self._hc_dphi = np.empty(0, dtype=np.float64)
            self._hc_has_trace = False
            self._hc_b = np.empty((0, 0), dtype=np.float64)
            self._hc_b_T = np.empty((0, 0), dtype=np.float64)

        # Preallocated workspace buffers for zero-allocation objective/gradient callbacks
        t_cnt = self.num_steps
        d = self.dim
        self._h_buf = np.empty((t_cnt, d, d), dtype=np.complex128)
        self._u_buf = np.empty((t_cnt, d, d), dtype=np.complex128)
        if self._mode == "unitary":
            self._x_buf = np.empty((t_cnt + 1, d, d), dtype=np.complex128)
            self._x_buf[0] = np.eye(d, dtype=np.complex128)
            self._p_buf = np.empty((t_cnt + 1, d, d), dtype=np.complex128)
            assert self._target_unitary is not None
            self._p_buf[t_cnt] = self._target_unitary
        else:
            self._x_buf = np.empty((t_cnt + 1, d), dtype=np.complex128)
            assert self._initial_state is not None and self._target_state is not None
            self._x_buf[0] = self._initial_state
            self._p_buf = np.empty((t_cnt + 1, d), dtype=np.complex128)
            self._p_buf[t_cnt] = self._target_state

    def _parse_bounds(
        self,
        amplitude_bounds: tuple[float | None, float | None]
        | Sequence[tuple[float | None, float | None]]
        | None,
    ) -> list[tuple[float | None, float | None]] | None:
        if amplitude_bounds is None:
            return None
        if (
            isinstance(amplitude_bounds, tuple)
            and len(amplitude_bounds) == 2
            and not isinstance(amplitude_bounds[0], (tuple, list))
        ):
            lo, hi = amplitude_bounds
            lo_v = None if lo is None else float(real(lo))
            hi_v = None if hi is None else float(real(hi))
            if lo_v is not None and hi_v is not None and lo_v > hi_v:
                raise ValidationError(f"amplitude_bounds lower ({lo_v}) > upper ({hi_v}).")
            return [(lo_v, hi_v)] * (self.num_steps * self.num_controls)
        if len(amplitude_bounds) != self.num_controls:
            raise ValidationError(
                f"Per-control amplitude_bounds must have length {self.num_controls}; "
                f"got {len(amplitude_bounds)}."
            )
        per_ctrl: list[tuple[float | None, float | None]] = []
        for idx, pair in enumerate(amplitude_bounds):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValidationError(f"amplitude_bounds[{idx}] must be a (low, high) pair.")
            lo_v = None if pair[0] is None else float(real(pair[0]))
            hi_v = None if pair[1] is None else float(real(pair[1]))
            if lo_v is not None and hi_v is not None and lo_v > hi_v:
                raise ValidationError(f"amplitude_bounds[{idx}] lower ({lo_v}) > upper ({hi_v}).")
            per_ctrl.append((lo_v, hi_v))
        return per_ctrl * self.num_steps

    def _validate_pulses(self, pulses: np.ndarray) -> np.ndarray:
        arr = np.asarray(pulses, dtype=np.float64)
        if arr.shape == (self.num_steps * self.num_controls,):
            arr = arr.reshape(self.num_steps, self.num_controls)
        if arr.shape != (self.num_steps, self.num_controls):
            raise ValidationError(
                f"pulses must have shape ({self.num_steps}, {self.num_controls}); got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValidationError("pulses contains non-finite values.")
        return arr

    def _assemble_hamiltonians(self, pulses: np.ndarray) -> np.ndarray:
        """Assemble ``H_k = H_0 + sum_m u[k, m] H_m`` into preallocated ``_h_buf``."""
        h_flat = self._h_buf.reshape(self.num_steps, self.dim * self.dim)
        np.matmul(pulses, self._hc_flat, out=h_flat)
        self._h_buf += self._h0[None, :, :]
        return self._h_buf

    def propagate(self, pulses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Propagate control pulses and return ``(slice_unitaries, final_unitary)``."""
        u_ctrl = self._validate_pulses(pulses)
        if self.dim == 2:
            phi = self._h0_phi + (u_ctrl @ self._hc_dphi if self._hc_has_trace else 0.0)
            if isinstance(phi, float):
                phi = np.full(self.num_steps, phi, dtype=np.float64)
            a = u_ctrl @ self._hc_b
            a += self._h0_a
            u_slices, _, _, _, _ = _su2_rodrigues_from_pauli(phi, a)
        else:
            h_batch = self._assemble_hamiltonians(u_ctrl)
            u_slices = batched_unitary_propagators(h_batch, self.dt)

        x_cur = np.eye(self.dim, dtype=np.complex128)
        x_next = np.empty_like(x_cur)
        for k in range(self.num_steps):
            np.matmul(u_slices[k], x_cur, out=x_next)
            x_cur, x_next = x_next, x_cur
        return u_slices, x_cur

    def evaluate_fidelity_and_gradient(
        self,
        pulses: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Compute exact fidelity ``F(u)`` and analytical gradient ``dF/du`` in one sweep.

        Returns ``(fidelity, grad_fidelity)`` where ``grad_fidelity`` has shape ``(T, M)``.
        """
        u_ctrl = self._validate_pulses(pulses)
        t_cnt = self.num_steps
        d = self.dim

        if d == 2:
            if self._hc_has_trace:
                phi = u_ctrl @ self._hc_dphi
                phi += self._h0_phi
            else:
                phi = np.full(t_cnt, self._h0_phi, dtype=np.float64)
            a = u_ctrl @ self._hc_b
            a += self._h0_a
            u_buf, exp_phi, theta, _, s1 = _su2_rodrigues_from_pauli(phi, a, out=self._u_buf)
            s2 = _dsinc_div_x(theta)
            eigvals = None
            eigvecs = None
            v_dag = None
        else:
            h_batch = self._assemble_hamiltonians(u_ctrl)
            eigvals, eigvecs = np.linalg.eigh(h_batch)
            v_dag = eigvecs.conj().swapaxes(-1, -2)
            phases = np.exp(-1.0j * self.dt * eigvals)
            np.matmul(eigvecs * phases[:, None, :], v_dag, out=self._u_buf)
            u_buf = self._u_buf
            exp_phi = None
            a = None
            s1 = None
            s2 = None

        # Single-pass forward and backward propagation
        u_dag = np.ascontiguousarray(u_buf.conj().swapaxes(-1, -2))
        x_buf = self._x_buf
        p_buf = self._p_buf

        if self._mode == "unitary":
            for k in range(t_cnt):
                np.matmul(u_buf[k], x_buf[k], out=x_buf[k + 1])
            for k in range(t_cnt - 1, 0, -1):
                np.matmul(u_dag[k], p_buf[k + 1], out=p_buf[k])

            assert self._target_unitary is not None
            g = complex(np.vdot(self._target_unitary, x_buf[t_cnt]))
            inv_norm = 1.0 / float(d * d)
            fid = float(min(1.0, max(0.0, (g.real * g.real + g.imag * g.imag) * inv_norm)))

            if d == 2:
                assert exp_phi is not None and a is not None and s1 is not None and s2 is not None
                m_batch = np.matmul(x_buf[:t_cnt], p_buf[1:].conj().swapaxes(-1, -2))
                m_scaled = m_batch * exp_phi[:, None, None]
                t0 = m_scaled[:, 0, 0] + m_scaled[:, 1, 1]
                tx = m_scaled[:, 0, 1] + m_scaled[:, 1, 0]
                ty = 1.0j * (m_scaled[:, 0, 1] - m_scaled[:, 1, 0])
                tz = m_scaled[:, 0, 0] - m_scaled[:, 1, 1]
                t_vec = np.stack((tx, ty, tz), axis=-1)
                a_dot_t = a[:, 0] * tx + a[:, 1] * ty + a[:, 2] * tz
                q_vec = (-s1 * t0 - 1.0j * s2 * a_dot_t)[:, None] * a - (1.0j * s1)[:, None] * t_vec
                dg = q_vec @ self._hc_b_T
                if self._hc_has_trace:
                    dg += (-1.0j * g) * self._hc_dphi[None, :]
            else:
                assert eigvals is not None and eigvecs is not None and v_dag is not None
                k_tilde = _daleckii_krein_kernel(eigvals, self.dt)
                m_batch = np.matmul(x_buf[:t_cnt], p_buf[1:].conj().swapaxes(-1, -2))
                m_eig = np.matmul(np.matmul(v_dag, m_batch), eigvecs)
                q_batch = np.matmul(np.matmul(eigvecs, m_eig * k_tilde), v_dag)
                dg = q_batch.reshape(t_cnt, d * d) @ self._hc_T_flat

            grad = (2.0 * inv_norm) * np.real(np.conj(g) * dg)
            return fid, np.ascontiguousarray(grad, dtype=np.float64)

        # State-to-state transfer mode
        for k in range(t_cnt):
            np.matmul(u_buf[k], x_buf[k], out=x_buf[k + 1])
        for k in range(t_cnt - 1, 0, -1):
            np.matmul(u_dag[k], p_buf[k + 1], out=p_buf[k])

        assert self._target_state is not None
        g = complex(np.vdot(self._target_state, x_buf[t_cnt]))
        fid = float(min(1.0, max(0.0, g.real * g.real + g.imag * g.imag)))

        if d == 2:
            assert exp_phi is not None and a is not None and s1 is not None and s2 is not None
            m_batch = x_buf[:t_cnt, :, None] * p_buf[1:].conj()[:, None, :]
            m_scaled = m_batch * exp_phi[:, None, None]
            t0 = m_scaled[:, 0, 0] + m_scaled[:, 1, 1]
            tx = m_scaled[:, 0, 1] + m_scaled[:, 1, 0]
            ty = 1.0j * (m_scaled[:, 0, 1] - m_scaled[:, 1, 0])
            tz = m_scaled[:, 0, 0] - m_scaled[:, 1, 1]
            t_vec = np.stack((tx, ty, tz), axis=-1)
            a_dot_t = a[:, 0] * tx + a[:, 1] * ty + a[:, 2] * tz
            q_vec = (-s1 * t0 - 1.0j * s2 * a_dot_t)[:, None] * a - (1.0j * s1)[:, None] * t_vec
            dg = q_vec @ self._hc_b_T
            if self._hc_has_trace:
                dg += (-1.0j * g) * self._hc_dphi[None, :]
        else:
            assert eigvals is not None and eigvecs is not None and v_dag is not None
            k_tilde = _daleckii_krein_kernel(eigvals, self.dt)
            phi_eig = np.einsum("tij,tj->ti", v_dag, x_buf[:t_cnt])
            chi_eig = np.einsum("tij,tj->ti", v_dag, p_buf[1:])
            m_eig = phi_eig[:, :, None] * chi_eig.conj()[:, None, :]
            q_batch = np.matmul(np.matmul(eigvecs, m_eig * k_tilde), v_dag)
            dg = q_batch.reshape(t_cnt, d * d) @ self._hc_T_flat

        grad = 2.0 * np.real(np.conj(g) * dg)
        return fid, np.ascontiguousarray(grad, dtype=np.float64)

    def _objective_and_grad(self, pulses_flat: np.ndarray) -> tuple[float, np.ndarray]:
        pulses = pulses_flat.reshape(self.num_steps, self.num_controls)
        fid, grad_fid = self.evaluate_fidelity_and_gradient(pulses)
        loss = 1.0 - fid
        grad_loss = -grad_fid

        if self.l2_reg > 0.0:
            coeff = self.l2_reg * self.dt
            loss += coeff * float(np.sum(pulses * pulses))
            grad_loss += (2.0 * coeff) * pulses

        if self.smoothness_reg > 0.0 and self.num_steps > 1:
            diffs = np.diff(pulses, axis=0)
            loss += self.smoothness_reg * float(np.sum(diffs * diffs))
            s_coeff = 2.0 * self.smoothness_reg
            grad_loss[:-1] -= s_coeff * diffs
            grad_loss[1:] += s_coeff * diffs

        return float(loss), grad_loss.ravel()

    def optimize(
        self,
        initial_pulses: np.ndarray | None = None,
        *,
        max_iter: int = 200,
        target_fidelity: float | None = None,
        ftol: float = 1e-12,
        gtol: float = 1e-9,
        seed: int | None = None,
    ) -> GRAPEResult:
        """Optimize control pulses via L-BFGS-B with exact analytical GRAPE gradients."""
        seed = resolve_seed(seed)
        from scipy.optimize import minimize

        max_it = integer(max_iter, "max_iter", 1)
        tf = None if target_fidelity is None else float(real(target_fidelity))
        if tf is not None and not (0.0 < tf <= 1.0):
            raise ValidationError(f"target_fidelity must be in (0, 1]; got {tf}.")

        if initial_pulses is None:
            rng = np.random.default_rng(integer(seed, "seed", 0))
            u0 = rng.normal(scale=0.1, size=(self.num_steps, self.num_controls))
            if self._bounds is not None:
                lo = np.array(
                    [-np.inf if b[0] is None else b[0] for b in self._bounds], dtype=np.float64
                ).reshape(self.num_steps, self.num_controls)
                hi = np.array(
                    [np.inf if b[1] is None else b[1] for b in self._bounds], dtype=np.float64
                ).reshape(self.num_steps, self.num_controls)
                u0 = np.clip(u0, lo, hi)
        else:
            u0 = self._validate_pulses(initial_pulses).copy()

        history: list[float] = []
        best_fid = -1.0
        best_x = u0.ravel().copy()
        nfev = 0

        class _EarlyStop(Exception):
            pass

        def _fun(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal best_fid, best_x, nfev
            nfev += 1
            loss, grad = self._objective_and_grad(x)
            # Reconstruct exact fidelity from cached propagation state
            if self._mode == "unitary":
                assert self._target_unitary is not None
                ov = complex(np.vdot(self._target_unitary, self._x_buf[self.num_steps]))
                fid = float(
                    min(
                        1.0,
                        max(0.0, (ov.real * ov.real + ov.imag * ov.imag) / (self.dim * self.dim)),
                    )
                )
            else:
                assert self._target_state is not None
                ov = complex(np.vdot(self._target_state, self._x_buf[self.num_steps]))
                fid = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
            history.append(fid)
            if fid > best_fid:
                best_fid = fid
                best_x = x.copy()
            if tf is not None and fid >= tf:
                raise _EarlyStop()
            return loss, grad

        stopped_early = False
        try:
            res = minimize(
                _fun,
                u0.ravel(),
                method="L-BFGS-B",
                jac=True,
                bounds=self._bounds,
                options={"maxiter": max_it, "ftol": float(real(ftol)), "gtol": float(real(gtol))},
            )
            opt_x = res.x
            nit = int(res.nit)
            converged = bool(res.success)
            message = str(res.message)
        except _EarlyStop:
            opt_x = best_x
            nit = len(history)
            converged = True
            stopped_early = True
            message = f"Reached target_fidelity ({tf})."

        pulses_opt = opt_x.reshape(self.num_steps, self.num_controls)
        _, final_u = self.propagate(pulses_opt)
        if self._mode == "unitary":
            assert self._target_unitary is not None
            ov = complex(np.vdot(self._target_unitary, final_u))
            final_fid = float(
                min(1.0, max(0.0, (ov.real * ov.real + ov.imag * ov.imag) / (self.dim * self.dim)))
            )
            final_state = None
        else:
            assert self._initial_state is not None and self._target_state is not None
            final_state = final_u @ self._initial_state
            ov = complex(np.vdot(self._target_state, final_state))
            final_fid = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))

        if not stopped_early and tf is not None and final_fid >= tf:
            converged = True

        return GRAPEResult(
            pulses=pulses_opt,
            fidelity=final_fid,
            infidelity=max(0.0, 1.0 - final_fid),
            final_unitary=final_u,
            final_state=final_state,
            num_iterations=nit,
            num_function_evals=nfev,
            converged=converged,
            message=message,
            fidelity_history=tuple(history),
        )


class QuantumHamiltonianDiscovery:
    """Ehrenfest sparse Pauli Hamiltonian discovery engine.

    Uses the exact Heisenberg/Ehrenfest dynamical relation

        d/dt <O_a>(t) = i <[H, O_a]>(t) = sum_m c_m * i <[P_m, O_a]>(t)

    to construct a real linear system ``A c = b`` from black-box quantum state
    trajectories or instantaneous expectation derivatives, then recovers the
    sparse Pauli coefficients ``c`` via least squares and L1-regularized
    ISTA/FISTA.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        candidate_basis: Sequence[str | PauliString] | None = None,
        max_weight: int | None = None,
        observables: Sequence[str | PauliString | np.ndarray] | None = None,
        l1_lambda: float = 1e-3,
        solver: str = "ista_lsq",
        support_threshold: float = 1e-3,
        max_iter: int = 5000,
        tol: float = 1e-10,
        fista: bool = True,
    ) -> None:
        self.num_qubits = integer(num_qubits, "num_qubits", 1)
        _require_choice(solver, _SOLVERS, "solver")
        self.solver = solver
        self.l1_lambda = float(real(l1_lambda))
        if self.l1_lambda < 0.0:
            raise ValidationError(f"l1_lambda must be >= 0; got {self.l1_lambda}.")
        self.support_threshold = float(real(support_threshold))
        if self.support_threshold < 0.0:
            raise ValidationError(f"support_threshold must be >= 0; got {self.support_threshold}.")
        self.max_iter = integer(max_iter, "max_iter", 1)
        self.tol = float(real(tol))
        if self.tol <= 0.0:
            raise ValidationError(f"tol must be > 0; got {self.tol}.")
        self.fista = bool(fista)

        if candidate_basis is None:
            mw = (
                min(self.num_qubits, 2)
                if max_weight is None
                else integer(max_weight, "max_weight", 1)
            )
            self.basis = _generate_pauli_basis(self.num_qubits, mw, include_identity=False)
        else:
            parsed_basis: list[str] = []
            seen: set[str] = set()
            identity = "I" * self.num_qubits
            for item in candidate_basis:
                word = item.paulis if isinstance(item, PauliString) else item
                word = _validate_pauli_word(word, self.num_qubits, name="candidate_basis term")
                if word == identity:
                    continue
                if word not in seen:
                    seen.add(word)
                    parsed_basis.append(word)
            if not parsed_basis:
                raise ValidationError(
                    "candidate_basis must contain at least one non-identity Pauli string."
                )
            self.basis = tuple(parsed_basis)

        if observables is None:
            obs_weight = max((_pauli_weight(w) for w in self.basis), default=1)
            obs_weight = min(self.num_qubits, max(obs_weight, min(self.num_qubits, 2)))
            self.observables: tuple[str | PauliString | np.ndarray, ...] = _generate_pauli_basis(
                self.num_qubits, obs_weight, include_identity=False
            )
        else:
            self.observables = self._normalize_observables(observables)

        # Cache Pauli commutator tables keyed by tuple of (word, coeff) for Pauli observables
        self._comm_table_cache: dict[
            tuple[tuple[int, str, float], ...],
            tuple[tuple[str, ...], list[tuple[int, int, float, str]]],
        ] = {}

    def _normalize_observables(
        self, observables: Sequence[str | PauliString | np.ndarray]
    ) -> tuple[str | PauliString | np.ndarray, ...]:
        if isinstance(observables, (str, bytes, Mapping)):
            raise ValidationError(
                "observables must be a non-empty sequence of Pauli strings or Hermitian matrices."
            )
        dim = 1 << self.num_qubits
        normalized: list[str | PauliString | np.ndarray] = []
        for ob in observables:
            if isinstance(ob, PauliString):
                word = _validate_pauli_word(ob.paulis, self.num_qubits, name="observable")
                coeff = float(ob.coefficient)
                if not np.isfinite(coeff):
                    raise ValidationError("PauliString observable coefficient must be finite.")
                if coeff == 1.0:
                    normalized.append(word)
                else:
                    normalized.append(PauliString(word, coeff))
            elif isinstance(ob, str):
                normalized.append(_validate_pauli_word(ob, self.num_qubits, name="observable"))
            else:
                raw_mat = np.asarray(ob)
                if raw_mat.dtype == np.bool_ or not np.issubdtype(raw_mat.dtype, np.number):
                    raise ValidationError(
                        f"Matrix observable must contain numeric values, not {raw_mat.dtype}."
                    )
                mat = np.asarray(raw_mat, dtype=np.complex128)
                if mat.shape != (dim, dim):
                    raise ValidationError(
                        f"Matrix observable must have shape ({dim}, {dim}); got {mat.shape}."
                    )
                if not np.all(np.isfinite(mat)):
                    raise ValidationError("Matrix observable must contain only finite entries.")
                if not np.allclose(mat, mat.conj().T, atol=1e-10):
                    raise ValidationError("Matrix observable must be Hermitian.")
                normalized.append(mat)
        if not normalized:
            raise ValidationError("observables must be non-empty.")
        return tuple(normalized)

    @staticmethod
    def default_probe_states(
        num_qubits: int,
        *,
        num_states: int | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Generate a well-conditioned set of pure initial probe states.

        Combines product Pauli eigenstates (|0>, |+>, |+i>) with Haar-random
        complex pure states to ensure full column rank of the Ehrenfest design matrix.
        """
        seed = resolve_seed(seed)
        width = integer(num_qubits, "num_qubits", 1)
        dim = 1 << width
        target_count = (
            max(6, 2 * width + 2) if num_states is None else integer(num_states, "num_states", 1)
        )
        seed_val = integer(seed, "seed", 0)
        rng = np.random.default_rng(seed_val)

        # Deterministic product states covering X, Y, Z local axes
        ket0 = np.array([1.0, 0.0], dtype=np.complex128)
        ketp = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
        ketpi = np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0)
        local_kets = (ket0, ketp, ketpi)

        states: list[np.ndarray] = []
        for idx in range(min(3, target_count)):
            st = local_kets[idx % 3]
            for q in range(1, width):
                st = np.kron(st, local_kets[(idx + q) % 3])
            states.append(st)

        while len(states) < target_count:
            raw = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
            norm = float(np.linalg.norm(raw))
            if norm > 1e-12:
                states.append(raw / norm)

        return np.stack(states, axis=0)

    @staticmethod
    def simulate_blackbox_trajectories(
        hamiltonian: Any,
        initial_states: np.ndarray | Sequence[np.ndarray],
        times: Sequence[float] | np.ndarray,
        *,
        noise_std: float = 0.0,
        seed: int | None = None,
    ) -> np.ndarray:
        """Generate exact black-box statevector trajectories ``|psi_s(t_k)>``.

        Returns an array of shape ``(num_states, num_times, 2**num_qubits)``.
        """
        num_qubits, h_mat = _hamiltonian_to_matrix(hamiltonian)
        raw_t = np.asarray(times)
        if (
            raw_t.dtype == np.bool_
            or np.iscomplexobj(raw_t)
            or not np.issubdtype(raw_t.dtype, np.number)
        ):
            raise ValidationError(
                f"times must contain real numeric values; got dtype {raw_t.dtype}."
            )
        try:
            t_arr = np.asarray(raw_t, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("times must be convertible to a 1D float array.") from exc
        if t_arr.ndim != 1 or t_arr.shape[0] < 2 or not np.all(np.isfinite(t_arr)):
            raise ValidationError("times must be a finite 1D array with at least 2 timestamps.")
        raw_init = np.asarray(initial_states)
        if raw_init.dtype == np.bool_ or not np.issubdtype(raw_init.dtype, np.number):
            raise ValidationError(
                f"initial_states must contain numeric values, not {raw_init.dtype}."
            )
        try:
            init_arr = np.asarray(raw_init, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise ValidationError("initial_states must be convertible to a complex array.") from exc
        if init_arr.ndim == 1:
            init_arr = init_arr[None, :]
        dim = 1 << num_qubits
        if init_arr.ndim != 2 or init_arr.shape[0] < 1 or init_arr.shape[1] != dim:
            raise ValidationError(
                f"initial_states must have shape (S >= 1, {dim}); got {init_arr.shape}."
            )
        normed = _normalize_statevectors_batch(init_arr, dim, "initial_state")
        traj = _exact_evolve_matrix(h_mat, normed, t_arr)
        noise_std = float(real(noise_std))
        if noise_std < 0.0:
            raise ValidationError(f"noise_std must be >= 0; got {noise_std}.")
        if noise_std > 0.0:
            seed_val = None if seed is None else integer(seed, "seed", 0)
            rng = np.random.default_rng(seed_val)
            pert = rng.normal(scale=noise_std, size=traj.shape) + 1.0j * rng.normal(
                scale=noise_std, size=traj.shape
            )
            traj = traj + pert
            norms = np.linalg.norm(traj, axis=-1, keepdims=True)
            traj = traj / np.maximum(norms, 1e-15)
        return traj

    def _compute_expectations(
        self,
        states: np.ndarray,
        obs_list: tuple[str | PauliString | np.ndarray, ...],
    ) -> np.ndarray:
        """Compute <psi|O_a|psi> for ``states`` of shape (..., 2^n), returning (..., A)."""
        batch_shape = states.shape[:-1]
        flat = states.reshape(-1, states.shape[-1])
        out = np.empty((flat.shape[0], len(obs_list)), dtype=np.float64)

        pauli_words = [
            ob if isinstance(ob, str) else ob.paulis
            for ob in obs_list
            if isinstance(ob, (str, PauliString))
        ]
        pauli_vals = _pauli_expectations_multi(flat, pauli_words) if pauli_words else {}

        for a, ob in enumerate(obs_list):
            if isinstance(ob, str):
                out[:, a] = pauli_vals[ob]
            elif isinstance(ob, PauliString):
                out[:, a] = float(ob.coefficient) * pauli_vals[ob.paulis]
            else:
                o_states = flat @ ob.T
                out[:, a] = np.einsum("si,si->s", np.conj(flat), o_states).real
        return out.reshape(batch_shape + (len(obs_list),))

    def _get_pauli_comm_table(
        self,
        pauli_obs_entries: tuple[tuple[int, str, float], ...],
    ) -> tuple[tuple[str, ...], list[tuple[int, int, float, str]]]:
        cached = self._comm_table_cache.get(pauli_obs_entries)
        if cached is not None:
            return cached
        entries: list[tuple[int, int, float, str]] = []
        unique_words: list[str] = []
        seen_words: set[str] = set()
        for a, ob_word, ob_coeff in pauli_obs_entries:
            for m, p_word in enumerate(self.basis):
                comm = _pauli_commutator_i(p_word, ob_word)
                if comm is None:
                    continue
                factor, res_word = comm
                entries.append((a, m, ob_coeff * factor, res_word))
                if res_word not in seen_words:
                    seen_words.add(res_word)
                    unique_words.append(res_word)
        result = (tuple(unique_words), entries)
        self._comm_table_cache[pauli_obs_entries] = result
        return result

    def _build_design_matrix_normalized(
        self,
        normed: np.ndarray,
        obs_list: tuple[str | PauliString | np.ndarray, ...],
    ) -> np.ndarray:
        n_states = normed.shape[0]
        n_obs = len(obs_list)
        n_basis = len(self.basis)
        design = np.zeros((n_states, n_obs, n_basis), dtype=np.float64)

        pauli_obs_entries: list[tuple[int, str, float]] = []
        matrix_obs_entries: list[tuple[int, np.ndarray]] = []
        for a, ob in enumerate(obs_list):
            if isinstance(ob, str):
                pauli_obs_entries.append((a, ob, 1.0))
            elif isinstance(ob, PauliString):
                pauli_obs_entries.append((a, ob.paulis, float(ob.coefficient)))
            else:
                matrix_obs_entries.append((a, ob))

        if pauli_obs_entries:
            unique_words, comm_entries = self._get_pauli_comm_table(tuple(pauli_obs_entries))
            pauli_exp = _pauli_expectations_multi(normed, unique_words)
            for a, m, scale, res_word in comm_entries:
                design[:, a, m] = scale * pauli_exp[res_word]

        if matrix_obs_entries:
            # <psi | i [P_m, O_a] | psi> = -2 * Im(<P_m psi | O_a psi>)
            p_states_list = [_apply_pauli_string(normed, p_word).conj() for p_word in self.basis]
            for a, ob in matrix_obs_entries:
                o_states = normed @ ob.T
                for m, p_conj in enumerate(p_states_list):
                    design[:, a, m] = -2.0 * np.einsum("si,si->s", p_conj, o_states).imag

        return design.reshape(n_states * n_obs, n_basis)

    def build_design_matrix(
        self,
        states: np.ndarray | Sequence[np.ndarray],
        *,
        observables: Sequence[str | PauliString | np.ndarray] | None = None,
    ) -> np.ndarray:
        """Assemble the Ehrenfest design matrix ``A`` of shape ``(S * A, M)``.

        Entry ``A[s * A + a, m] = i <psi_s | [P_m, O_a] | psi_s>``.
        """
        obs_list = (
            self.observables if observables is None else self._normalize_observables(observables)
        )
        raw_st = np.asarray(states)
        if raw_st.dtype == np.bool_ or not np.issubdtype(raw_st.dtype, np.number):
            raise ValidationError(f"states must contain numeric values, not {raw_st.dtype}.")
        try:
            st_arr = np.asarray(raw_st, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise ValidationError("states must be convertible to a complex array.") from exc
        if st_arr.ndim == 1:
            st_arr = st_arr[None, :]
        dim = 1 << self.num_qubits
        if st_arr.ndim != 2 or st_arr.shape[0] < 1 or st_arr.shape[1] != dim:
            raise ValidationError(f"states must have shape (S >= 1, {dim}); got {st_arr.shape}.")
        normed = _normalize_statevectors_batch(st_arr, dim, "state")
        return self._build_design_matrix_normalized(normed, obs_list)

    def _fit_coefficients(
        self,
        design: np.ndarray,
        target: np.ndarray,
        *,
        l1_lambda: float | None = None,
        solver: str | None = None,
        support_threshold: float | None = None,
    ) -> DiscoveredHamiltonian:
        lam = self.l1_lambda if l1_lambda is None else float(real(l1_lambda))
        if lam < 0.0:
            raise ValidationError(f"l1_lambda must be >= 0; got {lam}.")
        slv = self.solver if solver is None else _require_choice(solver, _SOLVERS, "solver")
        thresh = (
            self.support_threshold if support_threshold is None else float(real(support_threshold))
        )
        if thresh < 0.0:
            raise ValidationError(f"support_threshold must be >= 0; got {thresh}.")

        if design.shape[0] != target.shape[0]:
            raise ValidationError(
                f"Design matrix rows ({design.shape[0]}) do not match target length ("
                f"{target.shape[0]})."
            )

        if design.shape[0] > design.shape[1]:
            r_mat = np.linalg.qr(design, mode="r")
            svals = np.linalg.svd(r_mat, compute_uv=False)
        else:
            svals = np.linalg.svd(design, compute_uv=False)
        tol_rank = max(design.shape) * np.finfo(np.float64).eps * (svals[0] if len(svals) else 1.0)
        rank = int(np.sum(svals > tol_rank))
        is_full_col_rank = design.shape[0] >= design.shape[1] and len(svals) == design.shape[1]
        cond = (
            float(svals[0] / svals[-1])
            if (is_full_col_rank and svals[-1] > 1e-15)
            else float("inf")
        )

        iterations = 0
        if slv == "lstsq":
            c_raw, *_ = np.linalg.lstsq(design, target, rcond=None)
            c_final = np.where(np.abs(c_raw) > thresh, c_raw, 0.0)
        elif slv == "ista":
            c_ista, iterations = _solve_ista(
                design,
                target,
                l1_lambda=lam,
                max_iter=self.max_iter,
                tol=self.tol,
                fista=self.fista,
            )
            c_final = np.where(np.abs(c_ista) > thresh, c_ista, 0.0)
        else:  # "ista_lsq": L1 ISTA support discovery + OLS debiasing on active support
            c_ista, iterations = _solve_ista(
                design,
                target,
                l1_lambda=lam,
                max_iter=self.max_iter,
                tol=self.tol,
                fista=self.fista,
            )
            active = np.where(np.abs(c_ista) > thresh)[0]
            c_final = np.zeros(design.shape[1], dtype=np.float64)
            if len(active) > 0:
                c_active, *_ = np.linalg.lstsq(design[:, active], target, rcond=None)
                keep = np.abs(c_active) > thresh
                if np.any(keep) and not np.all(keep):
                    active = active[keep]
                    c_active, *_ = np.linalg.lstsq(design[:, active], target, rcond=None)
                elif not np.any(keep):
                    active = np.array([], dtype=np.int64)
                    c_active = np.array([], dtype=np.float64)
                c_final[active] = c_active

        residual = design @ c_final - target
        res_l2 = _safe_l2_norm(residual)
        residual_norm = float(res_l2 / math.sqrt(max(len(target), 1)))
        target_norm = _safe_l2_norm(target)
        rel_residual = (
            float(res_l2 / max(target_norm, 1e-15))
            if math.isfinite(res_l2) and math.isfinite(target_norm)
            else float("inf")
        )

        active_terms = tuple(
            (word, float(coeff))
            for word, coeff in zip(self.basis, c_final, strict=False)
            if abs(coeff) > 0.0
        )
        coeff_dict = {word: coeff for word, coeff in active_terms}

        return DiscoveredHamiltonian(
            num_qubits=self.num_qubits,
            coefficients=coeff_dict,
            basis=self.basis,
            raw_coefficients=c_final,
            active_terms=active_terms,
            residual_norm=residual_norm,
            relative_residual=rel_residual,
            design_matrix_rank=rank,
            design_matrix_condition=cond,
            solver=slv,
            l1_lambda=lam,
            iterations=iterations,
        )

    def discover_from_derivatives(
        self,
        states: np.ndarray | Sequence[np.ndarray],
        derivatives: np.ndarray | Sequence[Sequence[float]],
        *,
        observables: Sequence[str | PauliString | np.ndarray] | None = None,
        l1_lambda: float | None = None,
        solver: str | None = None,
        support_threshold: float | None = None,
    ) -> DiscoveredHamiltonian:
        """Recover sparse Pauli Hamiltonian from states and instantaneous d<O_a>/dt."""
        obs_list = (
            self.observables if observables is None else self._normalize_observables(observables)
        )
        design = self.build_design_matrix(states, observables=obs_list)
        raw_deriv = np.asarray(derivatives)
        if np.iscomplexobj(raw_deriv) or raw_deriv.dtype == np.bool_:
            raise ValidationError("derivatives must contain real numeric values.")
        try:
            deriv_arr = np.asarray(raw_deriv, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("derivatives must be convertible to a float array.") from exc
        if deriv_arr.ndim == 1:
            deriv_arr = deriv_arr[None, :]
        if deriv_arr.ndim != 2 or deriv_arr.shape[0] < 1 or deriv_arr.shape[1] != len(obs_list):
            raise ValidationError(
                f"derivatives must have shape (S >= 1, {len(obs_list)}); got {deriv_arr.shape}."
            )
        if not np.all(np.isfinite(deriv_arr)):
            raise ValidationError("derivatives contains non-finite values.")
        target = deriv_arr.reshape(-1)
        return self._fit_coefficients(
            design,
            target,
            l1_lambda=l1_lambda,
            solver=solver,
            support_threshold=support_threshold,
        )

    def discover_from_trajectories(
        self,
        trajectories: np.ndarray | Sequence[np.ndarray],
        times: Sequence[float] | np.ndarray,
        *,
        observables: Sequence[str | PauliString | np.ndarray] | None = None,
        observable_trajectories: np.ndarray | None = None,
        l1_lambda: float | None = None,
        solver: str | None = None,
        support_threshold: float | None = None,
    ) -> DiscoveredHamiltonian:
        """Recover sparse Pauli Hamiltonian from black-box statevector time series.

        Parameters
        ----------
        trajectories : ndarray of shape (S, T, 2^n) or (T, 2^n)
            Time-series statevector snapshots for ``S`` initial states at ``T``
            timestamps.
        times : 1D array-like of length T
            Strictly increasing timestamps.
        observables : optional sequence of Pauli strings or Hermitian matrices
            Overrides the instance's default observables.
        observable_trajectories : optional ndarray of shape (S, T, A)
            Precomputed or noisy expectation value trajectories ``<O_a>(t_k)``.
            When omitted, exact expectations are computed from ``trajectories``.
        """
        obs_list = (
            self.observables if observables is None else self._normalize_observables(observables)
        )
        raw_traj = np.asarray(trajectories)
        if raw_traj.dtype == np.bool_ or not np.issubdtype(raw_traj.dtype, np.number):
            raise ValidationError(
                f"trajectories must contain numeric values, not {raw_traj.dtype}."
            )
        try:
            traj = np.asarray(raw_traj, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise ValidationError("trajectories must be convertible to a complex array.") from exc
        if traj.ndim == 2:
            traj = traj[None, :, :]
        dim = 1 << self.num_qubits
        if traj.ndim != 3 or traj.shape[0] < 1 or traj.shape[2] != dim:
            raise ValidationError(
                f"trajectories must have shape (S >= 1, T, {dim}); got {traj.shape}."
            )
        n_states, n_times, _ = traj.shape
        raw_t = np.asarray(times)
        if (
            raw_t.dtype == np.bool_
            or np.iscomplexobj(raw_t)
            or not np.issubdtype(raw_t.dtype, np.number)
        ):
            raise ValidationError(
                f"times must contain real numeric values; got dtype {raw_t.dtype}."
            )
        try:
            t_arr = np.asarray(raw_t, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("times must be convertible to a 1D float array.") from exc
        if t_arr.ndim != 1 or t_arr.shape[0] != n_times or n_times < 2:
            raise ValidationError(
                f"times must be a 1D array of length {n_times} (>= 2); got shape {t_arr.shape}."
            )

        normed_flat = _normalize_statevectors_batch(traj.reshape(-1, dim), dim, "trajectory state")
        traj_normed = normed_flat.reshape(n_states, n_times, dim)

        if observable_trajectories is None:
            exp_vals = self._compute_expectations(traj_normed, obs_list)  # (S, T, A)
        else:
            raw_obs = np.asarray(observable_trajectories)
            if np.iscomplexobj(raw_obs) or raw_obs.dtype == np.bool_:
                raise ValidationError("observable_trajectories must contain real numeric values.")
            try:
                exp_vals = np.asarray(raw_obs, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "observable_trajectories must be convertible to a float array."
                ) from exc
            if exp_vals.ndim == 2 and n_states == 1:
                exp_vals = exp_vals[None, :, :]
            expected_shape = (n_states, n_times, len(obs_list))
            if exp_vals.shape != expected_shape:
                raise ValidationError(
                    f"observable_trajectories must have shape {expected_shape}; got "
                    f"{exp_vals.shape}."
                )
            if not np.all(np.isfinite(exp_vals)):
                raise ValidationError("observable_trajectories contains non-finite values.")

        # Vectorized time derivative across all initial states simultaneously along axis 1.
        derivs = _finite_difference_derivative(exp_vals, t_arr, axis=1)

        design = self._build_design_matrix_normalized(normed_flat, obs_list)
        target = derivs.reshape(-1)
        return self._fit_coefficients(
            design,
            target,
            l1_lambda=l1_lambda,
            solver=solver,
            support_threshold=support_threshold,
        )


@dataclass(frozen=True)
class TrotterPlan:
    """A bound Suzuki–Trotter step kept separate from its repeat count."""

    step: Circuit
    repetitions: int

    def __post_init__(self):
        if not isinstance(self.step, Circuit) or self.step.has_effects or self.step.parameters:
            raise ValidationError("The Trotter step must be a bound, unitary Circuit.")
        object.__setattr__(self, "repetitions", integer(self.repetitions, "repetitions", 1))

    @property
    def expanded_operations(self) -> int:
        return len(self.step.operations) * self.repetitions

    def materialize(self, *, max_operations: int = 100_000) -> Circuit:
        """Expand the loop only when a downstream backend requires a flat circuit."""
        if self.expanded_operations > integer(max_operations, "max_operations", 1):
            raise ResourceError("Trotter expansion exceeds max_operations.")
        phase = real(self.step.global_phase.evaluate({}))
        return Circuit(
            self.step.num_qubits,
            self.step.operations * self.repetitions if self.step.operations else (),
            num_clbits=self.step.num_clbits,
            global_phase=real(phase * self.repetitions) if phase else 0,
        )

    def to_openqasm3(self, **limits) -> str:
        """Export a counted loop without materializing its iterations."""
        from ..interop.adapters.openqasm import to_openqasm

        return to_openqasm(self.step, version=3, repetitions=self.repetitions, **limits)


class InverseCircuitDesigner:
    """Inverse metacompiler from target/discovered Hamiltonians to compact Trotter circuits.

    Compiles ``exp(-i H t)`` into a compact second-order Suzuki-Trotter OpenQML
    ``Circuit`` and verifies state fidelity against exact matrix exponential
    evolution across increasing Trotter step schedules.
    """

    def __init__(
        self,
        *,
        coeff_tol: float = 1e-12,
        default_trotter_steps: int = 8,
    ) -> None:
        self.coeff_tol = float(real(coeff_tol))
        if self.coeff_tol < 0.0:
            raise ValidationError(f"coeff_tol must be >= 0; got {self.coeff_tol}.")
        self.default_trotter_steps = integer(default_trotter_steps, "default_trotter_steps", 1)

    def plan_trotter(
        self,
        hamiltonian: Any,
        evolution_time: float,
        *,
        trotter_steps: int | None = None,
        order: int = 2,
        max_step_operations: int = 100_000,
    ) -> TrotterPlan:
        """Build one step and record repetition without expanding it."""
        steps = (
            self.default_trotter_steps
            if trotter_steps is None
            else integer(trotter_steps, "trotter_steps", 1)
        )
        step = self.compile_trotter(
            hamiltonian,
            real(evolution_time) / steps,
            trotter_steps=1,
            order=order,
            max_operations=max_step_operations,
        )
        return TrotterPlan(step, steps)

    def compile_trotter(
        self,
        hamiltonian: Any,
        evolution_time: float,
        *,
        trotter_steps: int | None = None,
        order: int = 2,
        max_operations: int = 100_000,
    ) -> Circuit:
        """Compile ``exp(-i H t)`` into a compact Suzuki-Trotter OpenQML ``Circuit``."""
        t = float(real(evolution_time))
        limit = integer(max_operations, "max_operations", 1)
        steps = (
            self.default_trotter_steps
            if trotter_steps is None
            else integer(trotter_steps, "trotter_steps", 1)
        )
        is_valid_int = not isinstance(order, (bool, np.bool_)) and isinstance(
            order, (int, np.integer)
        )
        if not is_valid_int or int(order) < 1 or (int(order) > 1 and int(order) % 2 != 0):
            raise ValidationError(
                f"Trotter order must be 1 or a positive even integer; got {order}."
            )
        order = int(order)

        num_qubits, term_map = _extract_hamiltonian_terms(hamiltonian, coeff_tol=self.coeff_tol)
        identity = "I" * num_qubits
        identity_coeff = term_map.pop(identity, 0.0)

        # Deterministic ordering: lowest Pauli weight first, then lexicographical.
        ordered_terms = sorted(term_map.items(), key=lambda kv: (_pauli_weight(kv[0]), kv[0]))

        builder = CircuitBuilder(num_qubits)
        if identity_coeff and t:
            builder.with_global_phase(-identity_coeff * t)

        if not ordered_terms or t == 0:
            return builder.build()

        # Gate-count upper bound before expanding recursive Suzuki factors.
        counts = []
        for word, _ in ordered_terms:
            nx, ny, nz = (word.count(axis) for axis in "XYZ")
            weight = nx + ny + nz
            counts.append(
                1
                if weight == 1 or (weight == 2 and 2 in (nx, ny, nz))
                else 2 * (weight - 1) + 1 + 2 * (nx + 2 * ny)
            )
        single = sum(counts)
        estimated = (
            single
            if len(counts) == 1
            else single * steps
            if order == 1
            else (2 * single - counts[-1]) * steps
        )
        if estimated > limit:
            raise ResourceError("Trotter expansion exceeds max_operations. Use plan_trotter.")
        if len(counts) > 1 and order > 2:
            for _ in range(order // 2 - 1):
                estimated *= 5
                if estimated > limit:
                    raise ResourceError("Suzuki recursion exceeds max_operations for this order.")

        dt = t / steps if len(counts) > 1 else t

        if order == 1 or len(ordered_terms) == 1:
            if len(ordered_terms) == 1:
                word, coeff = ordered_terms[0]
                _append_pauli_rotation(builder, word, 2.0 * coeff * t)
            else:
                for _ in range(steps):
                    for word, coeff in ordered_terms:
                        _append_pauli_rotation(builder, word, 2.0 * coeff * dt)
            return builder.build()

        if order > 2:

            def _emit_suzuki(step_dt: float, ord_k: int) -> None:
                if ord_k == 2:
                    for word, coeff in ordered_terms[:-1]:
                        _append_pauli_rotation(builder, word, coeff * step_dt)
                    last_w, last_c = ordered_terms[-1]
                    _append_pauli_rotation(builder, last_w, 2.0 * last_c * step_dt)
                    for word, coeff in reversed(ordered_terms[:-1]):
                        _append_pauli_rotation(builder, word, coeff * step_dt)
                    return
                u_k = 1.0 / (4.0 - 4.0 ** (1.0 / (ord_k - 1)))
                _emit_suzuki(u_k * step_dt, ord_k - 2)
                _emit_suzuki(u_k * step_dt, ord_k - 2)
                _emit_suzuki((1.0 - 4.0 * u_k) * step_dt, ord_k - 2)
                _emit_suzuki(u_k * step_dt, ord_k - 2)
                _emit_suzuki(u_k * step_dt, ord_k - 2)

            for _ in range(steps):
                _emit_suzuki(dt, order)
            return builder.build()

        # Compact 2nd-order Suzuki-Trotter with midpoint & inter-step boundary merging:
        # S_2(dt) = [prod_{m=0}^{M-2} U_m(dt/2)] U_{M-1}(dt) [prod_{m=M-2}^{0} U_m(dt/2)]
        # Across r steps, adjacent U_0(dt/2) * U_0(dt/2) fuse into U_0(dt).
        n_terms = len(ordered_terms)
        first_word, first_coeff = ordered_terms[0]
        last_word, last_coeff = ordered_terms[-1]

        # Opening half-step on first term
        _append_pauli_rotation(builder, first_word, first_coeff * dt)

        for step_idx in range(steps):
            # Forward sweep for terms 1 .. M-2 (half step -> angle = 2 * coeff * dt/2 = coeff * dt)
            for idx in range(1, n_terms - 1):
                word, coeff = ordered_terms[idx]
                _append_pauli_rotation(builder, word, coeff * dt)

            # Midpoint merged full-step on last term (angle = 2 * coeff * dt)
            _append_pauli_rotation(builder, last_word, 2.0 * last_coeff * dt)

            # Backward sweep for terms M-2 .. 1 (half step)
            for idx in range(n_terms - 2, 0, -1):
                word, coeff = ordered_terms[idx]
                _append_pauli_rotation(builder, word, coeff * dt)

            # Boundary term 0: merged full step between steps, closing half step at end
            if step_idx < steps - 1:
                _append_pauli_rotation(builder, first_word, 2.0 * first_coeff * dt)
            else:
                _append_pauli_rotation(builder, first_word, first_coeff * dt)

        return builder.build()

    def _resolve_initial_state(
        self,
        num_qubits: int,
        initial_state: np.ndarray | Circuit | None,
    ) -> tuple[np.ndarray, Circuit | None]:
        """Return ``(statevector, optional_prep_circuit)``."""
        dim = 1 << num_qubits
        if initial_state is None:
            psi0 = np.zeros(dim, dtype=np.complex128)
            psi0[0] = 1.0
            return psi0, None
        if isinstance(initial_state, Circuit):
            _require_circuit(initial_state)
            if initial_state.num_qubits != num_qubits:
                raise ValidationError(
                    f"initial_state circuit width ({initial_state.num_qubits}) "
                    f"does not match Hamiltonian width ({num_qubits})."
                )
            psi0 = np.asarray(dense_statevector(initial_state), dtype=np.complex128)
            return psi0, initial_state
        psi0 = _normalize_statevector(initial_state, num_qubits, "initial_state")
        return psi0, None

    def _build_prep_circuit(
        self,
        num_qubits: int,
        initial_state: np.ndarray | Circuit | None,
    ) -> tuple[np.ndarray, Circuit | None]:
        """Resolve ``initial_state`` and build any state-prep circuit once."""
        psi0, prep_circuit = self._resolve_initial_state(num_qubits, initial_state)
        if initial_state is None or prep_circuit is not None:
            return psi0, prep_circuit
        u_prep = _state_prep_unitary(psi0)
        prep_builder = CircuitBuilder(num_qubits)
        prep_builder.unitary(u_prep, *range(num_qubits))
        return psi0, prep_builder.build()

    def simulate_circuit_state(
        self,
        circuit: Circuit,
        initial_state: np.ndarray | Circuit | None = None,
    ) -> np.ndarray:
        """Simulate ``circuit`` applied to ``initial_state`` using OpenQML native statevector."""
        _require_circuit(circuit)
        num_qubits = circuit.num_qubits
        _, prep_circuit = self._build_prep_circuit(num_qubits, initial_state)

        if prep_circuit is None:
            return np.asarray(dense_statevector(circuit), dtype=np.complex128)

        full_circuit = prep_circuit.compose(circuit)
        return np.asarray(dense_statevector(full_circuit), dtype=np.complex128)

    def exact_evolve(
        self,
        hamiltonian: Any,
        evolution_time: float,
        initial_state: np.ndarray | Circuit | None = None,
    ) -> np.ndarray:
        """Compute exact ``exp(-i H t)|psi_0>`` using pure-NumPy eigendecomposition."""
        t = float(real(evolution_time))
        num_qubits, h_mat = _hamiltonian_to_matrix(hamiltonian)
        psi0, _ = self._resolve_initial_state(num_qubits, initial_state)
        return _exact_evolve_matrix(h_mat, psi0, t)

    def design(
        self,
        hamiltonian: Any,
        evolution_time: float,
        *,
        initial_state: np.ndarray | Circuit | None = None,
        trotter_steps: int | None = None,
        target_fidelity: float | None = None,
        max_trotter_steps: int = 64,
        step_schedule: Sequence[int] | None = None,
    ) -> InverseDesignReport:
        """Inverse-compile a Hamiltonian into a 2nd-order Trotter circuit and verify fidelity."""
        t = float(real(evolution_time))
        max_steps = integer(max_trotter_steps, "max_trotter_steps", 1)
        if target_fidelity is not None:
            tf = float(real(target_fidelity))
            if not (0.0 < tf <= 1.0):
                raise ValidationError(f"target_fidelity must be in (0, 1]; got {tf}.")
        else:
            tf = None

        num_qubits, term_map = _extract_hamiltonian_terms(hamiltonian, coeff_tol=self.coeff_tol)
        if term_map:
            pauli_sum = Hamiltonian(tuple(PauliString(w, c) for w, c in sorted(term_map.items())))
        else:
            pauli_sum = Hamiltonian((PauliString("I" * num_qubits, 0.0),))

        # Resolve initial state and state-prep circuit once across the schedule.
        psi0, prep_circuit = self._build_prep_circuit(num_qubits, initial_state)
        _, h_mat_full = _hamiltonian_to_matrix(hamiltonian)
        exact_state = _exact_evolve_matrix(h_mat_full, psi0, t)

        if step_schedule is not None:
            if isinstance(step_schedule, (str, bytes)):
                raise ValidationError("step_schedule must be a sequence of positive integers.")
            try:
                raw_steps = [integer(s, "step_schedule element", 1) for s in step_schedule]
            except TypeError as exc:
                raise ValidationError(
                    "step_schedule must be an iterable of positive integers."
                ) from exc
            if not raw_steps:
                raise ValidationError("step_schedule must be non-empty.")
            schedule = sorted(set(raw_steps))
        elif trotter_steps is not None:
            final_s = integer(trotter_steps, "trotter_steps", 1)
            # Build a short doubling ladder ending at final_s to verify monotonic convergence.
            cand: list[int] = []
            s = 1
            while s < final_s:
                cand.append(s)
                s *= 2
            cand.append(final_s)
            schedule = cand
        else:
            # Auto-escalation schedule up to max_steps (or default_trotter_steps if no
            # target_fidelity)
            limit = max_steps if tf is not None else self.default_trotter_steps
            schedule = []
            s = 1
            while s < limit:
                schedule.append(s)
                s *= 2
            schedule.append(limit)

        step_fidelities: list[tuple[int, float]] = []
        chosen_circuit: Circuit | None = None
        chosen_state: np.ndarray | None = None
        chosen_steps = schedule[-1]
        chosen_fidelity = 0.0

        for s in schedule:
            circ = self.compile_trotter(pauli_sum, t, trotter_steps=s, order=2)
            if prep_circuit is None:
                state = np.asarray(dense_statevector(circ), dtype=np.complex128)
            else:
                state = np.asarray(
                    dense_statevector(prep_circuit.compose(circ)), dtype=np.complex128
                )
            overlap = np.vdot(exact_state, state)
            fid = float(min(1.0, max(0.0, abs(overlap) ** 2)))
            step_fidelities.append((s, fid))
            chosen_circuit = circ
            chosen_state = state
            chosen_steps = s
            chosen_fidelity = fid
            if tf is not None and fid >= tf and step_schedule is None and trotter_steps is None:
                break

        assert chosen_circuit is not None and chosen_state is not None

        # Verify monotonic non-decreasing fidelity (up to 1e-12 floating-point tolerance)
        is_monotonic = all(
            step_fidelities[i + 1][1] >= step_fidelities[i][1] - 1e-12
            for i in range(len(step_fidelities) - 1)
        )

        # Phase-aligned L2 state error
        overlap = np.vdot(exact_state, chosen_state)
        phase = overlap / abs(overlap) if abs(overlap) > 1e-15 else 1.0
        state_l2_error = float(np.linalg.norm(exact_state - np.conj(phase) * chosen_state))

        gate_count = len(chosen_circuit.operations)
        two_qubit_gate_count = sum(1 for op in chosen_circuit.operations if len(op.qubits) >= 2)
        depth = _circuit_depth(chosen_circuit)

        return InverseDesignReport(
            circuit=chosen_circuit,
            hamiltonian=pauli_sum,
            num_qubits=num_qubits,
            evolution_time=t,
            trotter_steps=chosen_steps,
            trotter_order=2,
            fidelity=chosen_fidelity,
            infidelity=max(0.0, 1.0 - chosen_fidelity),
            state_l2_error=state_l2_error,
            gate_count=gate_count,
            two_qubit_gate_count=two_qubit_gate_count,
            circuit_depth=depth,
            step_fidelities=tuple(step_fidelities),
            is_monotonic=is_monotonic,
            exact_state=exact_state,
            compiled_state=chosen_state,
        )
