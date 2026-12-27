"""Sparse variational diagonalization in an imaginary-time-selected bitstring basis."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh

from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import Hamiltonian, SparseHamiltonian
from ..ir.parameters import real
from . import _rust
from ._pauli_native import pack_bitstrings
from .subspace_sim import _extract_pauli_masks


@dataclass(frozen=True)
class BitstringKrylovResult:
    """Ritz pair in the selected basis and its residual in the full Hilbert space."""

    num_qubits: int
    basis: tuple[int, ...]
    energy: float
    amplitudes: np.ndarray
    residual_norm: float


def _imaginary_time_score(coupling, delta, time):
    beta = 2.0 * abs(coupling)
    omega = math.hypot(beta, delta)
    t = math.tanh(0.5 * time * omega)
    scaled_beta = beta / omega
    scaled_delta = delta / omega
    # Avoid cancellation when the candidate's diagonal energy is much lower.
    diagonal = (
        1 + t * scaled_delta if delta >= 0 else (1 - t) + t * scaled_beta**2 / (1 - scaled_delta)
    )
    transfer = scaled_beta * t
    norm = math.hypot(diagonal, transfer)
    return (transfer / norm) ** 2 if norm else 1.0


def _eigensolve(matrix, diagonal, has_couplings):
    n = len(diagonal)
    if not has_couplings:
        selected = int(np.argmin(diagonal))
        coefficients = np.zeros(n)
        coefficients[selected] = 1
        return float(diagonal[selected]), coefficients
    if n <= 2:
        eigenvalues, vectors = eigh(matrix.toarray(), subset_by_index=(0, 0))
    else:
        # Probe every selected component with the same seeded starting vector.
        rng = np.random.default_rng(0)
        eigenvalues, vectors = eigsh(matrix, k=1, which="SA", v0=rng.standard_normal(n))
    return float(eigenvalues[0]), vectors[:, 0]


def _ritz_result(width, basis, matrix, energy, coefficients, exterior_norm):
    residual = math.hypot(
        np.linalg.norm(matrix @ coefficients - energy * coefficients), exterior_norm
    )
    if not math.isfinite(energy) or not math.isfinite(residual):
        raise ResourceError("Projected eigenproblem produced a nonfinite result.")
    coefficients.setflags(write=False)
    return BitstringKrylovResult(width, basis, energy, coefficients, residual)


def _native_ritz(width, seeds, diagonal_terms, transitions, limit, time):
    phase_masks, phase_values = [], []
    group_offsets = [0]
    for terms in transitions.values():
        for z, value in terms:
            phase_masks.append(z)
            phase_values.append((value.real, value.imag))
        group_offsets.append(len(phase_masks))

    # The monotone bit permutation preserves the integer tie-break of the frontier.
    used_bits = 0
    for mask in (*diagonal_terms, *transitions, *phase_masks, *seeds):
        used_bits |= mask
    active = tuple(_rust._set_bits(used_bits))
    blocks = max(1, (len(active) + 63) // 64)
    positions = {physical: 1 << compact for compact, physical in enumerate(active)}

    def packed(masks):
        return pack_bitstrings(
            (sum(positions[bit] for bit in _rust._set_bits(mask)) for mask in masks), blocks
        )

    basis, diagonal, offsets, targets, couplings = _rust.krylov_project(
        (
            packed(diagonal_terms),
            tuple(diagonal_terms.values()),
            packed(transitions),
            packed(phase_masks),
            np.asarray(phase_values).reshape(-1, 2),
            group_offsets,
            packed(seeds),
        ),
        limit,
        time,
    )
    basis = tuple(
        sum(
            1 << active[q]
            for q in _rust._set_bits(int.from_bytes(row.astype("<u8", copy=False), "little"))
        )
        for row in basis
    )
    n = len(basis)
    columns = np.repeat(np.arange(n), np.diff(offsets).astype(np.intp))
    inside = targets >= 0
    values = couplings.ravel().view(np.complex128)
    kept = values[inside]
    if not np.any(kept.imag):
        kept = kept.real
    matrix = csc_matrix(
        (
            np.concatenate((diagonal, kept)),
            (np.r_[np.arange(n), targets[inside]], np.r_[np.arange(n), columns[inside]]),
        ),
        shape=(n, n),
    )
    energy, coefficients = _eigensolve(matrix, diagonal, len(kept) > 0)
    exterior = values[~inside] * coefficients[columns[~inside]]
    ids = -1 - targets[~inside]
    norm = math.hypot(
        np.linalg.norm(np.bincount(ids, weights=exterior.real)),
        np.linalg.norm(np.bincount(ids, weights=exterior.imag)),
    )
    return _ritz_result(width, basis, matrix, energy, coefficients, norm)


def select_bitstring_subspace(
    hamiltonian: Hamiltonian | SparseHamiltonian,
    seed_bitstrings,
    *,
    imaginary_time: float,
    max_basis_states: int,
    max_memory_mb: float = 256,
    max_work: int = 50_000_000,
    backend: str = "auto",
) -> BitstringKrylovResult:
    """Select basis states with BARK scores and solve the projected Hermitian problem.

    The computational-basis integers use q0 as the most significant bit. Only
    nonzero Hamiltonian edges reachable from the caller's seeds are explored.
    The Ritz energy is variational; the residual does not certify a ground state
    outside the selected component or distinguish degenerate eigenvalues.
    Use ``backend="rust"`` to require native sparse projection.
    """
    if not isinstance(hamiltonian, (Hamiltonian, SparseHamiltonian)):
        raise ValidationError("Provide a Pauli Hamiltonian.")
    if backend not in ("auto", "rust", "python"):
        raise ValidationError("backend must be 'auto', 'rust', or 'python'.")
    native = backend != "python" and _rust.krylov_kernel() is not None
    if backend == "rust" and not native:
        raise BackendError("The Rust bitstring Krylov kernel is unavailable.")
    width = hamiltonian.num_qubits
    limit = integer(max_basis_states, "max_basis_states", 1)
    work_limit = integer(max_work, "max_work", 1)
    time = real(imaginary_time)
    if time <= 0:
        raise ValidationError("imaginary_time must be positive.")
    terms = hamiltonian.terms
    word_bytes = (width + 7) // 8
    kernel = get_compute_kernel()
    kernel.admit(len(terms) * (256 + 2 * word_bytes), max_memory_mb, itemsize=1)
    diagonals, transitions = {}, {}
    for term in terms:
        x, z, y = _extract_pauli_masks(term, width)
        if x:
            transitions.setdefault(x, []).append((z, (1j) ** (y % 4) * term.coefficient))
        else:
            diagonals.setdefault(z, []).append(term.coefficient)
    diagonal_terms = {z: math.fsum(coefficients) for z, coefficients in diagonals.items()}

    max_degree = len(transitions)
    storage = limit * (max_degree + 1)
    # Heap and cached diagonals can hold an entry for every explored edge.
    kernel.admit(storage * (448 + 2 * word_bytes), max_memory_mb, itemsize=1)
    kernel.admit(
        0,
        max_memory_mb,
        work=limit * (len(terms) + (max_degree + 1) * max(1, len(diagonals))),
        max_work=work_limit,
    )

    basis = {}
    for seed in seed_bitstrings:
        state = integer(seed, "seed bitstring")
        if state.bit_length() > width:
            raise ValidationError("Seed bitstring exceeds the Hamiltonian width.")
        if state in basis:
            raise ValidationError("Seed bitstrings must be distinct.")
        if len(basis) == limit:
            raise ValidationError("Seed count exceeds max_basis_states.")
        basis[state] = len(basis)
    if not basis:
        raise ValidationError("Supply at least one seed bitstring.")
    if native and (backend == "rust" or limit * max_degree >= 128):
        return _native_ritz(width, basis, diagonal_terms, transitions, limit, time)

    diagonal_cache = {}

    def diagonal(state):
        if state not in diagonal_cache:
            diagonal_cache[state] = math.fsum(
                (-value if (state & z).bit_count() % 2 else value)
                for z, value in diagonal_terms.items()
            )
        return diagonal_cache[state]

    def neighbors(state):
        for x, group in transitions.items():
            value = sum(-c if (z & state).bit_count() % 2 else c for z, c in group)
            if value:
                if not math.isfinite(abs(value)):
                    raise ValidationError("Hamiltonian matrix elements exceed finite precision.")
                yield state ^ x, value

    heap, best = [], {}
    anchor = min(map(diagonal, basis))

    def add_frontier(state):
        for other, coupling in neighbors(state):
            if other in basis:
                continue
            score = _imaginary_time_score(coupling, diagonal(other) - anchor, time)
            if score > best.get(other, -1):
                best[other] = score
                heapq.heappush(heap, (-score, other))

    if len(basis) < limit:
        for state in basis:
            add_frontier(state)
    while heap and len(basis) < limit:
        negative_score, state = heapq.heappop(heap)
        if best.get(state) != -negative_score:
            continue
        del best[state]
        basis[state] = len(basis)
        anchor = min(anchor, diagonal(state))
        if len(basis) < limit:
            add_frontier(state)

    rows, cols, values = [], [], []
    for state, column in basis.items():
        rows.append(column)
        cols.append(column)
        values.append(diagonal(state))
        for other, coupling in neighbors(state):
            if other in basis:
                rows.append(basis[other])
                cols.append(column)
                values.append(coupling)
    n = len(basis)
    data = np.asarray(values)
    if not np.any(data.imag):
        data = data.real
    matrix = csc_matrix((data, (rows, cols)), shape=(n, n))
    energy, coefficients = _eigensolve(
        matrix, np.fromiter(map(diagonal, basis), dtype=np.float64), len(values) > n
    )
    exterior = {}
    for state, column in basis.items():
        for other, coupling in neighbors(state):
            if other not in basis:
                exterior[other] = exterior.get(other, 0j) + coupling * coefficients[column]
    return _ritz_result(
        width, tuple(basis), matrix, energy, coefficients, np.linalg.norm(list(exterior.values()))
    )
