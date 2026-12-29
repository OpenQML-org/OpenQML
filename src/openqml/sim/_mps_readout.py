"""Exact Pauli contractions over one evolved open-boundary MPS."""

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError
from ..ir.observables import (
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)

# (bra index, ket index, Pauli matrix element)
_ELEMENTS = {
    "I": ((0, 0, 1), (1, 1, 1)),
    "X": ((0, 1, 1), (1, 0, 1)),
    "Y": ((0, 1, -1j), (1, 0, 1j)),
    "Z": ((0, 0, 1), (1, 1, -1)),
    "0": ((0, 0, 1),),
    "1": ((1, 1, 1),),
}


def sparse_readout_cone(circuit, observables, *, max_work, budget):
    """Project idle factors onto |0> before collecting the union of causal cones."""
    from ..ir._structure import remap_circuit
    from .readout import _causal_cone

    if circuit.has_effects:
        raise ResourceError("MPS requires a unitary circuit.")
    # Gate scanning and observable scanning are separate planning passes,
    # like the later routing and contraction passes. Bound each pass in its
    # own units rather than summing unlike phases; retained data still share
    # one memory budget.
    gate_work = len(circuit.operations) + sum(len(op.qubits) for op in circuit.operations)
    observable_work = 0
    reserve = 512 * len(circuit.operations) + 64 * sum(len(op.qubits) for op in circuit.operations)
    for observable in observables:
        for term in _pauli_terms(observable):
            if isinstance(term, SparsePauliString):
                size = support = len(term.sites)
            else:
                size = len(term.paulis)
                support = size - term.paulis.count("I")
            observable_work += 1 + size
            reserve += 384 + 192 * support
    if max(gate_work, observable_work) > max_work or reserve > budget:
        raise ResourceError("Sparse MPS readout descriptions exceed the work or memory budget.")

    touched = set()
    for gate in circuit.operations:
        if gate.name == "barrier":
            continue
        touched.update(gate.qubits)

    live = set()

    def project(term):
        if not term.coefficient:
            return (), 0.0
        sites = _pauli_sites(term)
        if any(q not in touched and axis in "XY" for q, axis in sites):
            return (), 0.0
        factors = tuple((q, axis) for q, axis in sites if q in touched)
        live.update(q for q, _ in factors)
        return factors, term.coefficient

    rows = tuple(tuple(map(project, _pauli_terms(ob))) for ob in observables)
    indices, wires = _causal_cone(circuit, live)
    loc = {q: i for i, q in enumerate(wires)}
    reduced = remap_circuit(
        circuit, loc, {}, operations=(circuit.operations[i] for i in indices), keep_phase=False
    )
    width = reduced.num_qubits

    def compact(sites, coefficient):
        return SparsePauliString(width, ((loc[q], axis) for q, axis in sites), coefficient)

    outputs = tuple(SparseHamiltonian(tuple(compact(*term) for term in row)) for row in rows)
    return reduced, outputs, wires, budget - reserve


def readout_word(term):
    if isinstance(term, SparsePauliString):
        return term.sites
    return term.paulis if term.paulis.count("I") < len(term.paulis) else ""


def projector_word(terms):
    """Recognize a one-wire projector before subtracting Pauli expectations."""
    if len(terms) == 2:
        a, b = terms
        if isinstance(a, SparsePauliString):
            if a.sites:
                a, b = b, a
            if (
                a.coefficient == 0.5
                and not a.sites
                and abs(b.coefficient) == 0.5
                and len(b.sites) == 1
                and b.sites[0][1] == "Z"
            ):
                return ((b.sites[0][0], "1" if b.coefficient < 0 else "0"),)
            return None
        if a.paulis.count("I") != len(a.paulis):
            a, b = b, a
        if (
            a.coefficient == 0.5
            and a.paulis.count("I") == len(a.paulis)
            and abs(b.coefficient) == 0.5
            and b.paulis.count("I") == len(b.paulis) - 1
            and "Z" in b.paulis
        ):
            return b.paulis.replace("Z", "1" if b.coefficient < 0 else "0")
    return None


_PAULI_CODES = {"I": 0, "X": 1, "Y": 2, "Z": 3, "0": 4, "1": 5}


def _load_mps_transfer_c():
    try:
        from . import _cpu_kernels as _ck
    except ImportError:
        return None, None, None
    return (
        getattr(_ck, "mps_transfer_left", None),
        getattr(_ck, "mps_transfer_right", None),
        getattr(_ck, "mps_pauli_expectation_batch", None),
    )


_MPS_TRANSFER_C, _MPS_TRANSFER_RIGHT_C, _MPS_PAULI_BATCH_C = _load_mps_transfer_c()


def _right_id(env, site, kernel):
    if (
        _MPS_TRANSFER_RIGHT_C is not None
        and isinstance(env, np.ndarray)
        and isinstance(site, np.ndarray)
        and env.dtype == np.complex128
        and site.dtype == np.complex128
    ):
        env_c = np.ascontiguousarray(env, dtype=np.complex128)
        site_c = np.ascontiguousarray(site, dtype=np.complex128)
        out = np.empty((site_c.shape[0], site_c.shape[0]), dtype=np.complex128)
        _MPS_TRANSFER_RIGHT_C(env_c, site_c, 0, out, True)
        return out
    a, b = site[:, 0, :], site[:, 1, :]
    return kernel.matmul(kernel.matmul(a, env), a.conj().T) + kernel.matmul(
        kernel.matmul(b, env), b.conj().T
    )


def _left(env, site, pauli, kernel):
    if (
        _MPS_TRANSFER_C is not None
        and isinstance(env, np.ndarray)
        and isinstance(site, np.ndarray)
        and env.dtype == np.complex128
        and site.dtype == np.complex128
    ):
        env_c = np.ascontiguousarray(env, dtype=np.complex128)
        site_c = np.ascontiguousarray(site, dtype=np.complex128)
        out = np.empty((site_c.shape[2], site_c.shape[2]), dtype=np.complex128)
        _MPS_TRANSFER_C(env_c, site_c, _PAULI_CODES[pauli], out, True)
        return out
    result = np.zeros((site.shape[2], site.shape[2]), dtype=complex)
    for s, t, coefficient in _ELEMENTS[pauli]:
        product = kernel.matmul(env, site[:, t, :])
        result += coefficient * kernel.matmul(site[:, s, :].conj().T, product)
    return result


def read_words(sites, order, words, workspace, *, max_work=None):
    """Share exact identity environments; retain only right boundaries actually used."""
    width = len(sites)
    words_list = list(words)
    n_words = len(words_list)
    if n_words == 0:
        return {}, 0
    sparse = isinstance(words_list[0], tuple)

    # Fast GIL-free OpenMP C99 batch path when all sites are complex128 ndarrays
    if (
        not sparse
        and _MPS_PAULI_BATCH_C is not None
        and (max_work is None or n_words * width <= max_work)
        and 4 * n_words * width + 32 * n_words + 32 * width <= workspace
        and width <= np.iinfo(np.int32).max
        and all(
            isinstance(s, np.ndarray) and s.dtype == np.complex128 and max(s.shape) <= 24
            for s in sites
        )
    ):
        codes = np.empty((n_words, width), dtype=np.int32)
        starts = np.empty(n_words, dtype=np.int32)
        stops = np.empty(n_words, dtype=np.int32)
        inner_steps = 0
        lookup = np.zeros(256, dtype=np.int32)
        for char, code in _PAULI_CODES.items():
            lookup[ord(char)] = code
        natural_order = all(q == j for j, q in enumerate(order))
        permutation = None if natural_order else np.asarray(order, dtype=np.intp)
        for idx, word in enumerate(words_list):
            raw = np.frombuffer(word.encode("ascii"), dtype=np.uint8)
            if permutation is not None:
                raw = raw[permutation]
            row = lookup[raw]
            codes[idx] = row
            if row.any():
                first = int(np.argmax(row != 0))
                last = width - int(np.argmax(row[::-1] != 0))
                starts[idx] = first
                stops[idx] = last
                inner_steps += last - first
            else:
                starts[idx] = 0
                stops[idx] = 1
                inner_steps += 1
        sites_c = [np.ascontiguousarray(s, dtype=np.complex128) for s in sites]
        out = np.empty(n_words, dtype=np.float64)
        _MPS_PAULI_BATCH_C(sites_c, codes, starts, stops, out, True)
        max_start = int(np.max(starts))
        min_stop = int(np.min(stops))
        shared_steps = max_start + (width - min_stop) + inner_steps
        return {word: float(out[idx]) for idx, word in enumerate(words_list)}, shared_steps

    unit = np.ones((1, 1), dtype=complex)
    kernel = get_compute_kernel()
    values = {}
    straight = n_words * width
    groups, boundaries = {}, set()
    shared_steps = straight
    # The direct path retains one environment and no width-sized strings per term.
    indexing = 512 * n_words + (40 * width if sparse else 0)
    if n_words > 1 and indexing <= workspace:
        inner = 0
        if sparse:
            positions = [0] * width
            for site, wire in enumerate(order):
                positions[wire] = site
        for word in words_list:
            if sparse:
                first = min(positions[q] for q, _ in word)
                stop = max(positions[q] for q, _ in word) + 1
            else:
                first = next((i for i, q in enumerate(order) if word[q] != "I"), 0)
                stop = next(
                    (i + 1 for i in range(width - 1, first - 1, -1) if word[order[i]] != "I"), 1
                )
            groups.setdefault(first, []).append((word, stop))
            boundaries.add(stop)
            inner += stop - first
        shared_steps = max(groups) + width - min(boundaries) + inner
        storage = indexing + sum(16 * sites[b - 1].shape[2] ** 2 for b in boundaries)
        if storage > workspace:
            shared_steps = straight
    if max_work is not None and min(straight, shared_steps) > max_work:
        raise ResourceError("MPS observable transfers exceed max_work.")
    if shared_steps >= straight:
        for word in words_list:
            env = unit
            labels = dict(word) if sparse else None
            for site, wire in zip(sites, order, strict=True):
                axis = labels.get(wire, "I") if sparse else word[wire]
                env = _left(env, site, axis, kernel)
            values[word] = float(env[0, 0].real)
        return values, straight

    right, env = {width: unit}, unit
    for i in range(width - 1, min(boundaries) - 1, -1):
        env = _right_id(env, sites[i], kernel)
        if i in boundaries:
            right[i] = env
    left = unit
    last_start = max(groups)
    for i in range(last_start + 1):
        for word, stop in groups.get(i, ()):
            env = left
            labels = dict(word) if sparse else None
            for j in range(i, stop):
                axis = labels.get(order[j], "I") if sparse else word[order[j]]
                env = _left(env, sites[j], axis, kernel)
            values[word] = float(np.sum(env * right[stop].T).real)
        if i < last_start:
            left = _left(left, sites[i], "I", kernel)
    return values, shared_steps
