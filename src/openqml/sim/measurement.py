"""Shared Pauli measurement plans, total shot budgets and covariance-aware estimates."""

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass, replace

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, NumericalError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities, ExecutionOptions, get_backend


def _allocate_shots(shots, importance):
    """Largest remainder allocation with exact conservation of integer shots."""
    if not np.isfinite(importance).all() or np.any(importance < 0) or not np.any(importance > 0):
        raise ValidationError(
            "Measurement importance must be finite, nonnegative, and positive in total."
        )
    ratios = [float(value).as_integer_ratio() for value in importance]
    denominator = max(d for _, d in ratios)
    weights = [n * (denominator // d) for n, d in ratios]
    count = len(weights)
    total = sum(weights)
    quotas = [divmod((shots - 2 * count) * weight, total) for weight in weights]
    allocation = [whole + 2 for whole, _ in quotas]
    remaining = shots - sum(allocation)
    order = sorted(range(count), key=lambda i: -quotas[i][1])
    for index in order[:remaining]:
        allocation[index] += 1
    return tuple(allocation)


@dataclass(frozen=True)
class MeasurementGroup:
    basis: str
    paulis: tuple[str, ...]
    coefficients: tuple[tuple[float, ...], ...]  # observables by terms


@dataclass(frozen=True)
class MeasurementPlan:
    num_qubits: int
    num_observables: int
    constants: tuple[float, ...]
    groups: tuple[MeasurementGroup, ...]

    def allocate(self, shots):
        """Distribute a total per-input-circuit budget, with >=2 shots per group."""
        integer(shots, "shots", 1)
        if shots > np.iinfo(np.int64).max:
            raise ValidationError("shots must fit in a signed 64-bit integer.")
        count = len(self.groups)
        if not count:
            return ()
        if shots < 2 * count:
            raise ValidationError(f"At least {2 * count} shots are needed for {count} groups.")
        scale = max(np.abs(g.coefficients).max() for g in self.groups)
        importance = np.asarray([np.abs(g.coefficients / scale).sum() for g in self.groups])
        return _allocate_shots(shots, importance)


@dataclass(frozen=True)
class EstimateResult:
    values: np.ndarray  # batch by observables
    covariance: np.ndarray  # covariance of the estimated means, batch by observables^2
    shots_per_group: tuple[int, ...]
    plan: MeasurementPlan
    group_sample_variances: np.ndarray | None = None

    @property
    def standard_errors(self):
        return np.sqrt(np.maximum(0, np.diagonal(self.covariance, axis1=-2, axis2=-1)))

    @property
    def shots_per_circuit(self):
        return sum(self.shots_per_group)

    @property
    def execution_count(self):
        return self.values.shape[0] * len(self.plan.groups)


def _measurement_observables(observables):
    if isinstance(observables, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        return (observables,)
    return _as_tuple(observables, "observables")


def measurement_plan(observables):
    """Greedy qubit-wise commuting groups shared across every output observable.

    Equal Pauli words are measured once even when reused in many Hamiltonians.
    Identity contributions are analytic and consume no shots. Grouping preserves
    covariance between outputs reconstructed from the same measurement record.
    """
    observables = _measurement_observables(observables)
    if not observables:
        raise ValidationError("A measurement plan needs at least one observable.")
    words, width = {}, None
    for index, observable in enumerate(observables):
        if not isinstance(
            observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            raise ValidationError("Measurement plans require Pauli observables.")
        for term in _pauli_terms(observable):
            if not isinstance(term, (PauliString, SparsePauliString)):
                raise ValidationError("Measurement plans require Pauli observables.")
            word = _dense_word(term)
            term_width = len(word)
            if width is not None and term_width != width:
                raise ValidationError("All measured observables must share a width.")
            width = term_width
            coefficients = words.setdefault(word, np.zeros(len(observables)))
            combined = float(coefficients[index]) + term.coefficient
            if not math.isfinite(combined):
                raise NumericalError("Combined Pauli coefficient exceeds finite precision.")
            coefficients[index] = combined
    constants = words.pop("I" * width, np.zeros(len(observables)))
    words = {word: coefficients for word, coefficients in words.items() if np.any(coefficients)}
    scale = max((abs(coefficients).max() for coefficients in words.values()), default=1)
    groups = []
    for word in sorted(words, key=lambda w: (-np.abs(words[w] / scale).sum(), w)):
        for group in groups:
            if all(a == "I" or b == "I" or a == b for a, b in zip(group[0], word, strict=True)):
                group[0] = "".join(
                    b if a == "I" else a for a, b in zip(group[0], word, strict=True)
                )
                group[1].append(word)
                break
        else:
            groups.append([word, [word]])
    return MeasurementPlan(
        width,
        len(observables),
        tuple(constants),
        tuple(
            MeasurementGroup(
                basis,
                tuple(paulis),
                tuple(tuple(row) for row in np.stack([words[p] for p in paulis], axis=1)),
            )
            for basis, paulis in groups
        ),
    )


def _rotate(circuit, basis):
    offset = circuit.num_clbits
    for wire, pauli in enumerate(basis):
        if pauli == "Y":
            circuit = circuit.sdg(wire).h(wire)
        elif pauli == "X":
            circuit = circuit.h(wire)
    for wire in range(circuit.num_qubits):
        circuit = circuit.measure(wire, offset + wire)
    return circuit


def _statistics(counts, group, width, shots):
    coefficients = np.asarray(group.coefficients)
    _, exponent = np.frexp(np.max(np.abs(coefficients), axis=1))
    coefficients = np.ldexp(coefficients, -exponent[:, None])
    mean = np.zeros(coefficients.shape[0])
    m2 = np.zeros((coefficients.shape[0], coefficients.shape[0]))
    total, origin = 0, None
    kernel = get_compute_kernel()
    for bits, count in counts.items():
        if (
            not isinstance(bits, str)
            or len(bits) != width
            or set(bits) - {"0", "1"}
            or isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            raise BackendError("A sampler returned invalid canonical measurement counts.")
        if count == 0:
            continue
        count = int(count)
        signs = np.asarray(
            [
                (-1) ** sum(int(b) for b, p in zip(bits, word, strict=True) if p != "I")
                for word in group.paulis
            ]
        )
        if origin is None:
            origin, total = signs, count
            continue
        # Subtract reference signs before scoring, so constant contributions
        # cannot erase the variation in a different Pauli term.
        delta = kernel.matmul(coefficients, signs - origin) - mean
        combined = total + count
        weight = count / combined
        m2 += (total / shots * weight) * np.outer(delta, delta)
        mean += weight * delta
        total = combined
    if total != shots:
        raise BackendError("Measurement counts do not match the requested shot allocation.")
    with np.errstate(over="ignore"):
        mean = np.ldexp(mean + kernel.matmul(coefficients, origin), exponent)
        covariance = np.ldexp(m2 / (shots - 1), exponent[:, None] + exponent[None, :])
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise NumericalError("Measurement mean or covariance exceeds finite precision.")
    return mean, covariance


def estimate(
    circuits,
    observables,
    bindings=None,
    *,
    shots=1024,
    backend="numpy",
    seed=None,
    max_qubits=None,
    max_memory_mb=256,
    max_branches=256,
    shots_per_group=None,
):
    """Sample grouped readouts with a total shot budget per original input circuit.

    The returned covariance includes shared-term correlations within each group.
    Independent random streams are used between groups. Standard errors are
    sample-based uncertainty estimates, not guaranteed confidence bounds.
    Only final readout-bit marginals are requested; old program records remain
    available until feedback has consumed them.
    """
    from .batch import _bound

    ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches)
    get_backend(backend)
    plan = measurement_plan(observables)
    allocation = plan.allocate(shots)
    if shots_per_group is not None:
        if isinstance(shots_per_group, (str, bytes, bytearray, Mapping, Set)):
            raise ValidationError("shots_per_group must be an ordered iterable of integers.")
        allocation = tuple(
            integer(n, "group shots", 2) for n in _as_tuple(shots_per_group, "shots_per_group")
        )
        if len(allocation) != len(plan.groups) or (allocation and sum(allocation) != shots):
            raise ValidationError("Group allocations must match the plan and total shot budget.")
    circuits = _bound(circuits, bindings)
    return _estimate_plan(
        circuits,
        plan,
        allocation,
        backend=backend,
        seed=seed,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
    )


def _estimate_plan(
    circuits, plan, allocation, *, backend, seed, max_qubits, max_memory_mb, max_branches
):
    from .batch import execute_batch

    if any(c.num_qubits != plan.num_qubits for c in circuits):
        raise ValidationError("Estimate requires circuits of the observable width.")
    values = np.broadcast_to(plan.constants, (len(circuits), plan.num_observables)).copy()
    covariance = np.zeros((len(circuits), plan.num_observables, plan.num_observables))
    group_variances = np.zeros((len(circuits), len(plan.groups)))
    if not circuits:
        return EstimateResult(values, covariance, allocation, plan, group_variances)
    streams = np.random.SeedSequence(seed).spawn(len(plan.groups))
    for group_index, (group, count, stream) in enumerate(
        zip(plan.groups, allocation, streams, strict=True)
    ):
        offsets = {}
        for row, c in enumerate(circuits):
            offsets.setdefault(c.num_clbits, []).append((row, _rotate(c, group.basis)))
        # Readout marginals do not need old program records once feedback has
        # consumed them. Group differing classical widths to preserve batching.
        substreams = stream.spawn(len(offsets)) if len(offsets) > 1 else (stream,)
        for (offset, items), substream in zip(offsets.items(), substreams, strict=True):
            results = execute_batch(
                [c for _, c in items],
                backend=backend,
                shots=count,
                seed=int(substream.generate_state(1)[0]),
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                classical_bits=tuple(range(offset, offset + plan.num_qubits)),
            )
            for (row, _), result in zip(items, results, strict=True):
                mean, cov = _statistics(result.counts, group, plan.num_qubits, count)
                with np.errstate(over="ignore", invalid="ignore"):
                    values[row] += mean
                    covariance[row] += cov
                    variance = np.trace(cov) * count
                if not math.isfinite(variance):
                    raise NumericalError("Measurement group variance exceeds finite precision.")
                group_variances[row, group_index] = max(0.0, variance)
    if not np.isfinite(values).all() or not np.isfinite(covariance).all():
        raise NumericalError("Combined measurement mean or covariance exceeds finite precision.")
    return EstimateResult(values, covariance, allocation, plan, group_variances)


@dataclass(frozen=True)
class AdaptiveEstimateResult:
    """Independent estimate; pilot variances are in units of variance_scale squared."""

    production: EstimateResult
    pilot_shots_per_group: tuple[int, ...]
    allocation_variances: tuple[float, ...]
    variance_scale: float = 1.0

    @property
    def values(self):
        return self.production.values

    @property
    def covariance(self):
        return self.production.covariance

    @property
    def standard_errors(self):
        return self.production.standard_errors

    @property
    def shots_per_circuit(self):
        return self.production.shots_per_circuit + sum(self.pilot_shots_per_group)

    @property
    def execution_count(self):
        return self.production.execution_count * (2 if self.pilot_shots_per_group else 1)


def estimate_adaptive(
    circuits,
    observables,
    bindings=None,
    *,
    shots=1024,
    pilot_shots=16,
    variance_floor=0.01,
    backend="numpy",
    seed=None,
    max_qubits=None,
    max_memory_mb=256,
    max_branches=256,
):
    """Allocate production shots by pilot covariance (Neyman allocation).

    The objective is the sum of output variances, averaged across batch rows.
    A positive bounded-score floor prevents zero pilot variance from starving
    a group. Independent production samples preserve conditional unbiasedness;
    pilot samples are NOT reused in the reported mean or covariance.
    This is an ideal-sampler allocation method, not hardware error mitigation or
    the full Bayesian/qudit AQUIRE algorithm (arXiv:2605.00682).
    """
    from .batch import _bound

    shots, pilot_shots = integer(shots, "shots", 1), integer(pilot_shots, "pilot_shots", 2)
    variance_floor = real(variance_floor)
    if not np.isfinite(variance_floor) or not 0 < variance_floor <= 1:
        raise ValidationError("variance_floor must lie in (0, 1].")
    observables = _measurement_observables(observables)
    plan = measurement_plan(observables)
    plan.allocate(shots)  # Validate the total budget before pilot execution.
    groups = len(plan.groups)
    bound = _bound(circuits, bindings)
    options = dict(
        backend=backend,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
    )
    if not groups or not bound:
        return AdaptiveEstimateResult(
            estimate(bound, observables, shots=shots, seed=seed, **options), (), ()
        )
    production_shots = shots - groups * pilot_shots
    if production_shots < 2 * groups:
        raise ValidationError(
            "Total shots must cover pilot shots and at least two production shots per group."
        )
    streams = np.random.SeedSequence(seed).spawn(2)
    scale = max(np.abs(g.coefficients).max() for g in plan.groups)
    # Scale only when direct squaring can lose the entire allocation or overflow.
    if not np.finfo(float).tiny ** 0.5 <= scale <= np.finfo(float).max ** 0.25:
        scaled_plan = replace(
            plan,
            constants=(0.0,) * plan.num_observables,
            groups=tuple(
                replace(
                    group, coefficients=tuple(map(tuple, np.asarray(group.coefficients) / scale))
                )
                for group in plan.groups
            ),
        )
    else:
        scale, scaled_plan = 1.0, plan
    pilot = _estimate_plan(
        bound,
        scaled_plan,
        (pilot_shots,) * groups,
        seed=int(streams[0].generate_state(1)[0]),
        **options,
    )
    bounds = np.asarray(
        [np.square(np.abs(g.coefficients).sum(axis=1)).sum() for g in scaled_plan.groups]
    )
    variance = np.maximum(pilot.group_sample_variances.mean(axis=0), variance_floor * bounds)
    if not np.isfinite(variance).all() or not np.any(variance > 0):
        raise ValidationError("Adaptive measurement variance exceeds finite precision.")
    allocation = _allocate_shots(production_shots, np.sqrt(variance))
    production = estimate(
        bound,
        observables,
        shots=production_shots,
        shots_per_group=allocation,
        seed=int(streams[1].generate_state(1)[0]),
        **options,
    )
    return AdaptiveEstimateResult(
        production, (pilot_shots,) * groups, tuple(float(v) for v in variance), scale
    )


@dataclass(frozen=True)
class ShotBackend:
    """Use any registered sampler for quantum-layer forwards and shift-rule backwards."""

    backend: object = "numpy"
    shots: int = 1024
    seed: int | None = None
    name: str = "shot-estimator"

    def __post_init__(self):
        integer(self.shots, "shots", 1)
        if self.shots > np.iinfo(np.int64).max:
            raise ValidationError("shots must fit in a signed 64-bit integer.")
        ExecutionOptions(seed=self.seed)
        sampler = get_backend(self.backend)
        caps = sampler.capabilities
        if not (
            caps.native_sampling
            or callable(getattr(sampler, "run", None))
            or (caps.density_matrix and callable(getattr(sampler, "run_density", None)))
        ):
            raise ValidationError("ShotBackend requires a sampling or state simulation backend.")

    @property
    def capabilities(self):
        native = get_backend(self.backend).capabilities
        return BackendCapabilities(
            gates=native.gates,
            max_qubits=native.max_qubits,
            native_expectations=True,
            native_sampling=True,
            density_matrix=native.density_matrix,
            channels=native.channels,
            reset=native.reset,
            classical_control=native.classical_control,
            classical_writes=native.classical_writes,
            runtime_loops=native.runtime_loops,
            runtime_index_checks=native.runtime_index_checks,
            mid_circuit_measurements=native.mid_circuit_measurements,
            measurement_expectations=native.mid_circuit_measurements,
            sparse_observables=True,
            device_type=native.device_type,
        )

    def expectations_batch(self, circuits, observables, *, options: ExecutionOptions):
        return estimate(
            circuits,
            observables,
            backend=self.backend,
            shots=self.shots,
            seed=self.seed if options.seed is None else options.seed,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        ).values

    def prepare_gradient_circuit(self, circuit):
        native = get_backend(self.backend)
        prepare = getattr(native, "prepare_gradient_circuit", None)
        return circuit if prepare is None else prepare(circuit)

    def sample_batch(self, circuits, shots, *, options):
        from ..runtime._validation import validate_shots
        from .batch import execute_batch

        return [
            result.counts
            for result in execute_batch(
                circuits,
                backend=self.backend,
                shots=validate_shots(shots),
                seed=self.seed if options.seed is None else options.seed,
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
            )
        ]

    def run(self, circuit, *, options):
        wrapped = get_backend(self.backend)
        if not callable(getattr(wrapped, "run", None)):
            backend_name = getattr(wrapped, "name", self.backend)
            raise ValidationError(
                f"ShotBackend(backend={backend_name!r}) only supports sample() and expectations() "
                "for this backend (statevector run() is unsupported)."
            )
        from .dense import statevector

        return statevector(
            circuit,
            backend=self.backend,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
        )

    def run_density(self, circuit, *, options):
        wrapped = get_backend(self.backend)
        if not (
            self.capabilities.density_matrix and callable(getattr(wrapped, "run_density", None))
        ):
            backend_name = getattr(wrapped, "name", self.backend)
            raise ValidationError(
                f"ShotBackend(backend={backend_name!r}) only supports sample() and expectations() "
                "for this backend (density-matrix run_density() is unsupported)."
            )
        from .density import density_matrix

        return density_matrix(
            circuit,
            backend=self.backend,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        )
