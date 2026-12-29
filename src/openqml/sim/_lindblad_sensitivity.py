"""Deterministic Fréchet actions on the two reachable Lindblad orbits."""

import math

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
)
from ..ir.parameters import real
from . import _rust
from .pauli_lindblad import (
    PauliLindbladSensitivity,
    _coherent_transitions,
    _hamiltonian_terms,
    _hamiltonian_wires,
    _local_decay,
    _local_masks,
    _pauli_decay,
    _physical_sites,
    _sites,
)

_BUDGET_ERROR = "Pauli Lindblad sensitivity exceeds its orbit, memory or work budget."


def _row(word, terms, decay):
    value = -math.fsum(decay.get(site, 0.0) for site in _sites(*word))
    if value:
        yield word, value
    for x, z, value in _coherent_transitions(*word, terms):
        yield (x, z), value


def _python_graph(initial, base, tangent, limits, stride):
    row_limit, edge_limit, work_limit = limits
    words = [initial]
    positions = {initial: 0}
    primal = ([], [], [0])
    jvp = ([], [], [0])
    work = edges = 0

    def append_row(generator, destination, index):
        nonlocal work, edges
        terms, decay = generator
        work += stride * (len(terms) + 1)
        if work > work_limit:
            raise ResourceError(_BUDGET_ERROR)
        values, columns, offsets = destination
        for label, coefficient in _row(words[index], terms, decay):
            if not math.isfinite(coefficient):
                raise NumericalError(
                    "Pauli Lindblad sensitivity coefficients exceed finite precision."
                )
            if label not in positions:
                if len(words) == row_limit:
                    raise ResourceError(_BUDGET_ERROR)
                positions[label] = len(words)
                words.append(label)
            edges += 1
            if edges > edge_limit:
                raise ResourceError(_BUDGET_ERROR)
            columns.append(positions[label])
            values.append(coefficient)
        offsets.append(len(values))

    i = 0
    while i < len(words):
        append_row(base, primal, i)
        i += 1
    for row in range(i):
        append_row(tangent, jvp, row)
    while i < len(words):
        append_row(base, primal, i)
        i += 1
    return words, primal, jvp, work


def _action(matrix, vector, time, remaining):
    if not matrix.nnz or not time:
        return vector
    if remaining < matrix.nnz:
        raise ResourceError(_BUDGET_ERROR)
    remaining -= matrix.nnz
    with np.errstate(over="raise", invalid="raise"):
        try:
            matrix = matrix * time
        except FloatingPointError as exc:
            raise NumericalError(
                "Pauli Lindblad exponential scale exceeds finite precision."
            ) from exc

    def apply(a, x):
        nonlocal remaining
        remaining -= a.nnz * (1 if x.ndim == 1 else x.shape[1])
        if remaining < 0:
            raise ResourceError(_BUDGET_ERROR)
        return a @ x

    adjoint = matrix.T

    def multiply(x):
        return apply(matrix, x)

    def transpose(x):
        return apply(adjoint, x)

    operator = LinearOperator(
        matrix.shape,
        dtype=np.float64,
        matvec=multiply,
        matmat=multiply,
        rmatvec=transpose,
        rmatmat=transpose,
    )
    trace = float(matrix.diagonal().sum())
    if not math.isfinite(trace):
        raise NumericalError("Pauli Lindblad exponential scale exceeds finite precision.")
    with np.errstate(over="raise", invalid="raise"):
        try:
            return expm_multiply(operator, vector, traceA=trace)
        except (FloatingPointError, OverflowError) as exc:
            raise NumericalError(
                "Pauli Lindblad exponential action exceeded finite precision."
            ) from exc


def value_and_jvp(
    plan,
    observable,
    time,
    h_tangent,
    rate_tangents,
    time_tangent,
    state,
    mps,
    row_limit,
    work_limit,
    backend,
):
    if not isinstance(observable, (PauliString, SparsePauliString)):
        raise ValidationError("Provide a single Pauli observable.")
    width = len(observable.paulis) if isinstance(observable, PauliString) else observable.num_qubits
    if width != plan.num_qubits:
        raise ValidationError("Observable and Hamiltonian widths must match.")
    if state is not None and not callable(state):
        raise ValidationError("initial_expectation must be callable.")
    if mps is not None and state is not None:
        raise ValidationError("Supply only one initial expectation source.")
    if h_tangent is not None and (
        not isinstance(h_tangent, (Hamiltonian, SparseHamiltonian)) or h_tangent.num_qubits != width
    ):
        raise ValidationError("Provide a Pauli Hamiltonian tangent of the circuit width.")
    time, time_tangent = real(time), real(time_tangent)
    if time < 0 or backend not in ("auto", "rust", "python"):
        raise ValidationError("Require nonnegative time and backend 'auto', 'rust', or 'python'.")
    work = math.inf if work_limit is None else integer(work_limit, "max_work", 1)
    rows = None if row_limit is None else integer(row_limit, "max_orbit_states", 1)
    budget = get_compute_kernel()._prepare_budget(plan._memory).max_bytes
    physical_decay = (
        {} if rate_tangents is None else _pauli_decay(rate_tangents, width, signed=True)
    )
    observable_sites = _pauli_sites(observable)
    wires, locations = plan._coordinates(
        _hamiltonian_wires(h_tangent)
        | {q for q, _ in observable_sites}
        | {q for q, _ in physical_decay}
    )
    tangent_terms = () if h_tangent is None else _hamiltonian_terms(h_tangent, locations)
    tangent_decay = _local_decay(physical_decay, locations)
    initial = _local_masks(observable_sites, locations)
    word_bytes = (len(wires) + 7) // 8
    scale = observable.coefficient

    def moment(x, z):
        if state is None:
            return float(x == 0)
        value = real(state(SparsePauliString(width, _physical_sites(x, z, wires))))
        if abs(value) > 1:
            raise ValidationError("Initial Pauli expectations must lie in [-1, 1].")
        return value

    active = initial[0] | initial[1]
    for x, z, _ in (*plan._hamiltonian, *tangent_terms):
        active |= x | z
    stride = 2 * ((active.bit_count() + 63) // 64)
    available = budget - plan._model_bytes
    available -= (len(tangent_terms) + len(tangent_decay)) * (576 + 2 * word_bytes)
    available -= sum(192 + (q.bit_length() + 7) // 8 for q in wires)
    readout = None
    if mps is not None:
        from ._lindblad_mps import InitialMPS

        readout = InitialMPS(mps, width, available, rows, wires=wires)
        available = readout.available
    if initial == (0, 0) or scale == 0.0:
        return PauliLindbladSensitivity(scale, 0.0, 1, 1, "analytic")
    # Each stored label has a physical mask as well as its compact native row.
    capacity = min(available // (2 * (384 + 16 * stride + 2 * word_bytes)), np.iinfo(np.int32).max)
    rows = capacity if rows is None else min(rows, capacity)
    edges = min(available // 320, np.iinfo(np.int32).max)
    if rows < 1 or edges < 0:
        raise ResourceError(_BUDGET_ERROR)

    base = plan._hamiltonian, plan._decay
    tangent = tangent_terms, tangent_decay

    def initial_moments(labels, remaining):
        if readout is not None:
            return readout.read(labels, remaining)
        return np.fromiter(
            (moment(*label) for label in labels), dtype=np.float64, count=len(labels)
        ), 0

    if time == 0:
        if mps is not None:
            row_work = (len(base[0]) + 1) * stride if time_tangent else 0
            if row_work > work:
                raise ResourceError(_BUDGET_ERROR)
            transitions = tuple(_row(initial, *base)) if time_tangent else ()
            labels = (initial, *(label for label, _ in transitions))
            values, _ = initial_moments(labels, work - row_work)
            derivative = (
                scale
                * time_tangent
                * math.fsum(
                    coeff * value for (_, coeff), value in zip(transitions, values[1:], strict=True)
                )
            )
            if not math.isfinite(derivative):
                raise NumericalError("Pauli Lindblad sensitivity exceeds finite precision.")
            return PauliLindbladSensitivity(scale * float(values[0]), derivative, 1, 1, "analytic")
        value = moment(*initial)
        if not time_tangent:
            return PauliLindbladSensitivity(scale * value, 0.0, 1, 1, "analytic")
        if (len(base[0]) + 1) * stride > work:
            raise ResourceError(_BUDGET_ERROR)
        immediate = math.fsum(
            coeff * (value if label == initial else moment(*label))
            for label, coeff in _row(initial, *base)
        )
        derivative = scale * time_tangent * immediate
        if not math.isfinite(derivative):
            raise NumericalError("Pauli Lindblad sensitivity exceeds finite precision.")
        return PauliLindbladSensitivity(scale * value, derivative, 1, 1, "analytic")

    api = _rust.lindblad_jvp_api() if backend != "python" else (None, None)
    native = all(api)
    if not native and backend == "rust":
        raise BackendError("The Rust Pauli Lindblad sensitivity kernel is unavailable.")
    limits = rows, edges, work
    if native:
        labels, primal, direction, used = _rust.lindblad_jvp_graph(
            api, base[0], tangent[0], base[1], tangent[1], initial, limits
        )
    else:
        labels, primal, direction, used = _python_graph(initial, base, tangent, limits, stride)
    n = len(labels)
    p = len(direction[2]) - 1
    generator = csr_matrix(primal, shape=(n, n))
    moments, read_work = initial_moments(labels, work - used)
    remaining = work - used - read_work
    if len(direction[0]):
        dgenerator = csr_matrix(direction, shape=(p, n))
        augmented = bmat(((generator[:p, :p], dgenerator), (None, generator)), format="csr")
        solved = _action(augmented, np.concatenate((np.zeros(p), moments)), time, remaining)
        values = solved[p:]
        jvp = float(solved[0])
    else:
        values = _action(generator, moments, time, remaining)
        jvp = 0.0
    if time_tangent:
        a, b = generator.indptr[:2]
        jvp += time_tangent * float(generator.data[a:b] @ values[generator.indices[a:b]])
    result = scale * float(values[0]), scale * jvp
    if not all(map(math.isfinite, result)):
        raise NumericalError("Pauli Lindblad sensitivity exceeds finite precision.")
    return PauliLindbladSensitivity(*result, n, p, "rust" if native else "python")
