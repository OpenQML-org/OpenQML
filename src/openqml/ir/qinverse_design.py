"""Quantum inverse-design metacompiler and Ehrenfest sparse Pauli Hamiltonian discovery.

Pure NumPy + native OpenQML IR / Statevector implementation (zero top-level
torch/jax/scipy dependencies).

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
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ValidationError, _require_choice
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
    "InverseCircuitDesigner",
    "InverseDesignReport",
    "QuantumHamiltonianDiscovery",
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


def _apply_pauli_string(state: np.ndarray, word: str) -> np.ndarray:
    """Apply a Pauli string to a statevector (or batch of statevectors) in O(k * 2^n)."""
    arr = np.asarray(state, dtype=np.complex128)
    n = len(word)
    batch_shape = arr.shape[:-1]
    tensor = np.array(arr.reshape(batch_shape + (2,) * n), dtype=np.complex128, copy=True)
    offset = len(batch_shape)
    for axis, ch in enumerate(word):
        if ch == "I":
            continue
        ax = offset + axis
        idx0 = [slice(None)] * tensor.ndim
        idx1 = [slice(None)] * tensor.ndim
        idx0[ax] = 0
        idx1[ax] = 1
        t0 = tuple(idx0)
        t1 = tuple(idx1)
        if ch == "Z":
            tensor[t1] = -tensor[t1]
        elif ch == "X":
            tmp = tensor[t0].copy()
            tensor[t0] = tensor[t1]
            tensor[t1] = tmp
        elif ch == "Y":
            tmp = tensor[t0].copy()
            tensor[t0] = -1.0j * tensor[t1]
            tensor[t1] = 1.0j * tmp
    return tensor.reshape(arr.shape)


def _pauli_expectation_batch(states: np.ndarray, word: str) -> np.ndarray:
    """Return real <psi|P|psi> for a batch of statevectors of shape (..., 2^n)."""
    p_states = _apply_pauli_string(states, word)
    return np.einsum("...i,...i->...", np.conj(states), p_states).real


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


def _exact_evolve_matrix(
    h_matrix: np.ndarray,
    initial_states: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Compute exact exp(-i H t)|psi> via pure-NumPy eigendecomposition.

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
    eigvals, eigvecs = np.linalg.eigh(h_matrix)
    scalar_time = np.ndim(times) == 0
    t_arr = np.atleast_1d(np.asarray(times, dtype=np.float64))
    single_state = initial_states.ndim == 1
    psi0 = np.atleast_2d(np.asarray(initial_states, dtype=np.complex128))

    # Project initial states into eigenbasis: coeffs[s, k] = <v_k | psi0_s>
    coeffs = psi0 @ np.conj(eigvecs)  # (S, D)
    # Phase factors: phases[t, k] = exp(-i E_k t)
    phases = np.exp(-1.0j * np.outer(t_arr, eigvals))  # (T, D)
    # Evolved in eigenbasis: (S, T, D)
    evolved_eig = coeffs[:, None, :] * phases[None, :, :]
    # Transform back: psi(s, t) = V @ evolved_eig(s, t)
    evolved = np.einsum("ij,stj->sti", eigvecs, evolved_eig)

    if single_state and scalar_time:
        return evolved[0, 0]
    if single_state:
        return evolved[0]
    if scalar_time:
        return evolved[:, 0, :]
    return evolved


def _finite_difference_derivative(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Compute time derivative d(values)/dt along axis 0 with high-order accuracy.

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
    values = np.asarray(raw_vals, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError("values contains non-finite values.")

    n_t = t.shape[0]
    if values.ndim < 1 or values.shape[0] != n_t:
        raise ValidationError(
            f"Time axis length mismatch: values has "
            f"{values.shape[0] if values.ndim >= 1 else 0} steps, times has {n_t}."
        )

    if n_t == 2:
        slope = (values[1] - values[0]) / dt_vec[0]
        return np.stack([slope, slope], axis=0)

    is_uniform = bool(np.allclose(dt_vec, dt_vec[0], rtol=1e-7, atol=0.0))
    if is_uniform and n_t >= 5:
        dt = float(np.mean(dt_vec))
        deriv = np.empty_like(values, dtype=np.float64)
        inv_12dt = 1.0 / (12.0 * dt)
        # 4th-order central differences for interior points 2 .. n_t - 3
        deriv[2:-2] = (
            -values[4:] + 8.0 * values[3:-1] - 8.0 * values[1:-3] + values[:-4]
        ) * inv_12dt
        # 4th-order one-sided stencils at boundaries
        deriv[0] = (
            -25.0 * values[0]
            + 48.0 * values[1]
            - 36.0 * values[2]
            + 16.0 * values[3]
            - 3.0 * values[4]
        ) * inv_12dt
        deriv[1] = (
            -3.0 * values[0] - 10.0 * values[1] + 18.0 * values[2] - 6.0 * values[3] + values[4]
        ) * inv_12dt
        deriv[-2] = (
            -values[-5]
            + 6.0 * values[-4]
            - 18.0 * values[-3]
            + 10.0 * values[-2]
            + 3.0 * values[-1]
        ) * inv_12dt
        deriv[-1] = (
            3.0 * values[-5]
            - 16.0 * values[-4]
            + 36.0 * values[-3]
            - 48.0 * values[-2]
            + 25.0 * values[-1]
        ) * inv_12dt
        return deriv

    return np.gradient(values, t, axis=0, edge_order=2)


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
    ISTA/FISTA.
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
    gram = 0.5 * (gram + gram.T)
    rhs = (design_s.T @ target_s) / float(n_samples)

    eigvals = np.linalg.eigvalsh(gram)
    lipschitz = float(max(eigvals[-1], 0.0))
    if lipschitz <= 1e-15:
        return np.zeros(n_features, dtype=np.float64), 0

    step = 1.0 / lipschitz
    alpha = step * lam_s

    c = np.zeros(n_features, dtype=np.float64)
    y = c.copy()
    t_k = 1.0
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        grad = gram @ y - rhs
        c_next = _soft_threshold(y - step * grad, alpha)
        diff_norm = float(np.linalg.norm(c_next - c))
        ref_norm = max(1e-12, float(np.linalg.norm(c_next)))
        if fista:
            # Adaptive restart (O'Donoghue & Candes 2015) prevents momentum overshoot.
            if float(np.dot(y - c_next, c_next - c)) > 0.0:
                t_k = 1.0
                y = c_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
                y = c_next + ((t_k - 1.0) / t_next) * (c_next - c)
                t_k = t_next
        else:
            y = c_next
        c = c_next
        if diff_norm <= tol * ref_norm:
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
    if abs(angle) <= 1e-15:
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
            self.observables: tuple[str | np.ndarray, ...] = _generate_pauli_basis(
                self.num_qubits, obs_weight, include_identity=False
            )
        else:
            self.observables = self._normalize_observables(observables)

    def _normalize_observables(
        self, observables: Sequence[str | PauliString | np.ndarray]
    ) -> tuple[str | np.ndarray, ...]:
        if isinstance(observables, (str, bytes, Mapping)):
            raise ValidationError(
                "observables must be a non-empty sequence of Pauli strings or Hermitian matrices."
            )
        dim = 1 << self.num_qubits
        normalized: list[str | np.ndarray] = []
        for ob in observables:
            if isinstance(ob, PauliString):
                normalized.append(
                    _validate_pauli_word(ob.paulis, self.num_qubits, name="observable")
                )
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
        seed: int = 42,
    ) -> np.ndarray:
        """Generate a well-conditioned set of pure initial probe states.

        Combines product Pauli eigenstates (|0>, |+>, |+i>) with Haar-random
        complex pure states to ensure full column rank of the Ehrenfest design matrix.
        """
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
        if init_arr.ndim != 2 or init_arr.shape[0] < 1 or init_arr.shape[1] != (1 << num_qubits):
            raise ValidationError(
                f"initial_states must have shape (S >= 1, {1 << num_qubits}); got {init_arr.shape}."
            )
        normed = np.stack(
            [_normalize_statevector(row, num_qubits, "initial_state") for row in init_arr],
            axis=0,
        )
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
        obs_list: tuple[str | np.ndarray, ...],
    ) -> np.ndarray:
        """Compute <psi|O_a|psi> for ``states`` of shape (..., 2^n), returning (..., A)."""
        out = np.empty(states.shape[:-1] + (len(obs_list),), dtype=np.float64)
        for a, ob in enumerate(obs_list):
            if isinstance(ob, str):
                out[..., a] = _pauli_expectation_batch(states, ob)
            else:
                o_states = np.einsum("ij,...j->...i", ob, states)
                out[..., a] = np.einsum("...i,...i->...", np.conj(states), o_states).real
        return out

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
        if st_arr.ndim != 2 or st_arr.shape[0] < 1 or st_arr.shape[1] != (1 << self.num_qubits):
            raise ValidationError(
                f"states must have shape (S >= 1, {1 << self.num_qubits}); got {st_arr.shape}."
            )
        normed = np.stack(
            [_normalize_statevector(row, self.num_qubits, "state") for row in st_arr],
            axis=0,
        )
        n_states = normed.shape[0]
        n_obs = len(obs_list)
        n_basis = len(self.basis)

        design = np.zeros((n_states, n_obs, n_basis), dtype=np.float64)

        # Cache expectations of Pauli words that appear in i[P_m, O_a] across states.
        pauli_exp_cache: dict[str, np.ndarray] = {}
        basis_mats: dict[str, np.ndarray] = {}

        for a, ob in enumerate(obs_list):
            if isinstance(ob, str):
                for m, p_word in enumerate(self.basis):
                    comm = _pauli_commutator_i(p_word, ob)
                    if comm is None:
                        continue
                    factor, res_word = comm
                    exp_vec = pauli_exp_cache.get(res_word)
                    if exp_vec is None:
                        exp_vec = _pauli_expectation_batch(normed, res_word)
                        pauli_exp_cache[res_word] = exp_vec
                    design[:, a, m] = factor * exp_vec
            else:
                for m, p_word in enumerate(self.basis):
                    p_mat = basis_mats.get(p_word)
                    if p_mat is None:
                        p_mat = _pauli_string_matrix(p_word)
                        basis_mats[p_word] = p_mat
                    comm_mat = 1.0j * (p_mat @ ob - ob @ p_mat)
                    c_states = normed @ comm_mat.T
                    design[:, a, m] = np.einsum("si,si->s", np.conj(normed), c_states).real

        return design.reshape(n_states * n_obs, n_basis)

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

        normed_flat = np.stack(
            [
                _normalize_statevector(row, self.num_qubits, "trajectory state")
                for row in traj.reshape(-1, dim)
            ],
            axis=0,
        )
        traj = normed_flat.reshape(n_states, n_times, dim)

        if observable_trajectories is None:
            exp_vals = self._compute_expectations(traj, obs_list)  # (S, T, A)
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

        # Compute d<O_a>/dt along time axis for each initial state.
        derivs = np.empty_like(exp_vals, dtype=np.float64)
        for s in range(n_states):
            derivs[s] = _finite_difference_derivative(exp_vals[s], t_arr)

        flat_states = traj.reshape(n_states * n_times, dim)
        flat_derivs = derivs.reshape(n_states * n_times, len(obs_list))

        return self.discover_from_derivatives(
            flat_states,
            flat_derivs,
            observables=obs_list,
            l1_lambda=l1_lambda,
            solver=solver,
            support_threshold=support_threshold,
        )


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

    def compile_trotter(
        self,
        hamiltonian: Any,
        evolution_time: float,
        *,
        trotter_steps: int | None = None,
        order: int = 2,
    ) -> Circuit:
        """Compile ``exp(-i H t)`` into a compact Suzuki-Trotter OpenQML ``Circuit``."""
        t = float(real(evolution_time))
        steps = (
            self.default_trotter_steps
            if trotter_steps is None
            else integer(trotter_steps, "trotter_steps", 1)
        )
        if isinstance(order, (bool, np.bool_)) or order not in (1, 2):
            raise ValidationError(f"Trotter order must be 1 or 2; got {order}.")

        num_qubits, term_map = _extract_hamiltonian_terms(hamiltonian, coeff_tol=self.coeff_tol)
        identity = "I" * num_qubits
        identity_coeff = term_map.pop(identity, 0.0)

        # Deterministic ordering: lowest Pauli weight first, then lexicographical.
        ordered_terms = sorted(term_map.items(), key=lambda kv: (_pauli_weight(kv[0]), kv[0]))

        builder = CircuitBuilder(num_qubits)
        if abs(identity_coeff * t) > 1e-15:
            builder.with_global_phase(-identity_coeff * t)

        if not ordered_terms or abs(t) <= 1e-15:
            return builder.build()

        dt = t / float(steps)

        if order == 1 or len(ordered_terms) == 1:
            if len(ordered_terms) == 1:
                word, coeff = ordered_terms[0]
                _append_pauli_rotation(builder, word, 2.0 * coeff * t)
            else:
                for _ in range(steps):
                    for word, coeff in ordered_terms:
                        _append_pauli_rotation(builder, word, 2.0 * coeff * dt)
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

    def simulate_circuit_state(
        self,
        circuit: Circuit,
        initial_state: np.ndarray | Circuit | None = None,
    ) -> np.ndarray:
        """Simulate ``circuit`` applied to ``initial_state`` using OpenQML native statevector."""
        _require_circuit(circuit)
        num_qubits = circuit.num_qubits
        psi0, prep_circuit = self._resolve_initial_state(num_qubits, initial_state)

        if initial_state is None:
            return np.asarray(dense_statevector(circuit), dtype=np.complex128)

        if prep_circuit is not None:
            full_circuit = prep_circuit.compose(circuit)
            return np.asarray(dense_statevector(full_circuit), dtype=np.complex128)

        # Pure-state vector preparation via exact unitary embedded in CircuitBuilder
        u_prep = _state_prep_unitary(psi0)
        prep_builder = CircuitBuilder(num_qubits)
        prep_builder.unitary(u_prep, *range(num_qubits))
        full_circuit = prep_builder.build().compose(circuit)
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

        exact_state = self.exact_evolve(hamiltonian, t, initial_state)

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
            state = self.simulate_circuit_state(circ, initial_state)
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
