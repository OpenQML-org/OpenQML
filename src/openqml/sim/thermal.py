"""Matrix-free random-walk trace estimation for sparse Pauli Hamiltonians."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import BackendError, NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..ir.parameters import real


@dataclass(frozen=True, slots=True)
class ThermalPartitionEstimate:
    """Estimate of the normalized trace with the identity energy removed.

    Both the mean and its standard error are in units of
    exp(beta * identity_energy) / 2**num_qubits. Individual draws can be
    negative. The logarithm of a positive sample mean is not unbiased.
    """

    num_qubits: int
    beta: float
    identity_energy: float
    mean: float
    standard_error: float | None
    samples: int
    backend: str = "analytic"
    workers: int = 1

    @property
    def log_partition(self) -> float | None:
        if self.mean <= 0:
            return None
        return (
            self.num_qubits * math.log(2.0)
            - self.beta * self.identity_energy
            + math.log(self.mean)
        )

    @property
    def free_energy(self) -> float | None:
        log_partition = self.log_partition
        if log_partition is None or self.beta == 0:
            return None
        return -log_partition / self.beta


def estimate_thermal_partition(
    hamiltonian: Hamiltonian | SparseHamiltonian | PauliString | SparsePauliString,
    beta: float,
    *,
    samples: int,
    stop_probability: float = 0.5,
    seed: int | None = None,
    max_memory_mb: float | None = None,
    backend: str = "auto",
    workers: int | None = None,
) -> ThermalPartitionEstimate:
    """Estimate Tr(exp(-beta H)) with independent pairs of random-walk features.

    Inspired by Walking the Hypercube (arXiv:2612.17359). For a uniformly
    sampled computational-basis state x, the expected walk feature is
    exp(-beta H/2)|x>. The real inner product of two conditionally independent
    features therefore estimates the normalized partition function without
    time discretization or allocating a Hilbert-space vector. Arbitrary
    Hermitian Pauli strings, including noncommuting and Y terms, are supported.
    Identity terms and inactive wires are handled analytically.

    The estimator can have large variance at low temperature. A resource or
    numerical error aborts the entire estimate rather than dropping walks.
    """
    if not isinstance(
        hamiltonian, (Hamiltonian, SparseHamiltonian, PauliString, SparsePauliString)
    ):
        raise ValidationError("Expected a Pauli observable or Hamiltonian.")
    beta = real(beta)
    stop = real(stop_probability)
    count = integer(samples, "samples", 1)
    if beta < 0 or not 0 < stop < 1:
        raise ValidationError("beta must be nonnegative and stop_probability must be in (0, 1).")
    if backend not in ("auto", "python", "rust"):
        raise ValidationError("backend must be auto, python or rust.")
    if workers is not None:
        workers = integer(workers, "workers", 1)
        if workers > np.iinfo(np.uintp).max or backend == "python":
            raise ValidationError("workers must fit a platform integer and require Rust.")
    seed = None if seed is None else integer(seed, "seed")
    from . import _rust

    native = backend != "python" and _rust.thermal_partition_kernel() is not None
    if not native and (backend == "rust" or workers is not None):
        raise BackendError("Rust thermal partition estimator is unavailable.")
    budget = resolve_memory_budget_bytes(max_memory_mb)
    width = (
        len(hamiltonian.paulis) if isinstance(hamiltonian, PauliString) else hamiltonian.num_qubits
    )
    terms = _pauli_terms(hamiltonian)
    # Pack only nonidentity sites: even an enormous declared register can
    # have a few participating wires.
    active = set()
    identity = 0.0
    for term in terms:
        if term.coefficient:
            sites = _pauli_sites(term)
            if sites:
                active.update(q for q, _ in sites)
            else:
                identity += term.coefficient
            if len(active) * 128 > budget:
                raise ResourceError("Thermal active-wire layout exceeds max_memory_mb.")
    if not math.isfinite(identity) or not math.isfinite(beta * identity):
        raise NumericalError("Non-finite identity energy shift.")
    if beta == 0 or not active:
        return ThermalPartitionEstimate(width, beta, identity, 1.0, 0.0, count)
    positions = {q: i for i, q in enumerate(sorted(active))}
    n = len(positions)
    key_bytes = 128 + (n + 7) // 8
    packed = {}
    for term in terms:
        if not term.coefficient:
            continue
        x = z = 0
        for q, axis in _pauli_sites(term):
            bit = 1 << positions[q]
            if axis in ("X", "Y"):
                x |= bit
            if axis in ("Z", "Y"):
                z |= bit
        if x or z:
            key = (x, z)
            if key not in packed and 256 + 2 * key_bytes > (
                budget - n * 256 - len(packed) * (256 + 2 * key_bytes)
            ):
                raise ResourceError("Thermal Pauli term layout exceeds max_memory_mb.")
            packed[key] = packed.get(key, 0.0) + term.coefficient
    packed = {key: val for key, val in packed.items() if val}
    if not packed:
        return ThermalPartitionEstimate(width, beta, identity, 1.0, 0.0, count)
    coefficients = np.array(list(packed.values()), dtype=np.float64)
    if not np.all(np.isfinite(coefficients)):
        raise NumericalError("Combined thermal coefficients exceed finite precision.")
    # Normalize before summing to avoid overflow for large coefficient scales.
    absolute = np.abs(coefficients)
    absolute /= np.max(absolute)
    cdf = np.cumsum(absolute)
    cdf /= cdf[-1]
    probability = np.diff(cdf, prepend=0.0)
    if np.any(probability <= 0):
        raise NumericalError("Thermal term probabilities cannot be resolved at this precision.")
    survival = 1.0 - stop
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        factors = (-0.5 * beta * coefficients / probability) / survival
    if not np.all(np.isfinite(factors)):
        raise NumericalError("Thermal walk weights exceed finite precision.")
    phase = (1, 1j, -1, -1j)
    moves = [(x, z, phase[(x & z).bit_count() % 4]) for x, z in packed]
    reserve = n * 256 + len(packed) * (512 + 2 * key_bytes)
    entries = (budget - reserve) // (2 * key_bytes)
    if entries < 2:
        raise ResourceError("Thermal random-walk workspace exceeds max_memory_mb.")
    if native:
        blocks = (n + 63) // 64
        if count > np.iinfo(np.uint64).max:
            raise ValidationError("Native thermal sample count must fit uint64.")
        words = np.empty((len(packed), 2 * blocks), dtype=np.uint64)
        for i, (x, z) in enumerate(packed):
            words[i, 0::2] = np.frombuffer(x.to_bytes(8 * blocks, "little"), dtype="<u8")
            words[i, 1::2] = np.frombuffer(z.to_bytes(8 * blocks, "little"), dtype="<u8")
        stream = resolve_seed(seed)
        if stream > np.iinfo(np.uint64).max:
            raise ValidationError("Native thermal seed must fit uint64.")
        mean, error, active_workers = _rust.thermal_partition(
            words, cdf, factors, n, entries, count, stream, workers or 0, stop
        )
        return ThermalPartitionEstimate(
            width, beta, identity, mean, error if count > 1 else None, count, "rust", active_workers
        )
    rng = np.random.default_rng(seed)
    mask = (1 << n) - 1
    byte_count = (n + 7) // 8

    def feature(start, limit):
        values = {start: 1.0 + 0j}
        state = start
        weight = 1.0 + 0j
        step = 0
        while rng.random() >= stop:
            step += 1
            j = int(np.searchsorted(cdf, rng.random(), side="right"))
            x, z, local_phase = moves[j]
            sign = -1 if (state & z).bit_count() & 1 else 1
            state ^= x
            weight *= (factors[j] / step) * sign * local_phase
            if state not in values and len(values) >= limit:
                raise ResourceError("Thermal random-walk feature exceeds max_memory_mb.")
            value = values.get(state, 0j) + weight
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                raise NumericalError("Thermal random-walk feature overflow.")
            values[state] = value
        return values

    mean = m2 = 0.0
    for i in range(1, count + 1):
        start = int.from_bytes(rng.bytes(byte_count), "little") & mask
        left = feature(start, entries - 1)
        right = feature(start, entries - len(left))
        try:
            value = math.fsum(
                (v.conjugate() * right.get(key, 0j)).real for key, v in left.items()
            )
        except (OverflowError, ValueError) as exc:
            raise NumericalError("Thermal feature overlap exceeds finite precision.") from exc
        delta = value - mean
        mean += delta / i
        m2 += delta * (value - mean)
        if not math.isfinite(mean) or not math.isfinite(m2):
            raise NumericalError("Thermal sampling statistics exceed finite precision.")
    error = math.sqrt(max(0.0, m2 / (count - 1) / count)) if count > 1 else None
    return ThermalPartitionEstimate(width, beta, identity, mean, error, count, "python")
