"""Matrix-free Pauli-parity trajectories for unital Lindblad dynamics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import MissingDependencyError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _site_masks,
)
from ..ir.parameters import real
from ._pauli_orbit import PauliOrbit
from .pauli import _rotation_sign

_AXES = "XYZ"


def _sites(x, z):
    active = x | z
    while active:
        bit = active & -active
        yield bit.bit_length() - 1, "IXZY"[bool(x & bit) + 2 * bool(z & bit)]
        active ^= bit


def _hamiltonian_terms(hamiltonian, locations):
    combined = {}
    for term in hamiltonian.terms:
        sites = _pauli_sites(term)
        if sites and term.coefficient:
            combined.setdefault(_local_masks(sites, locations), []).append(term.coefficient)
    return tuple(
        (x, z, coefficient)
        for (x, z), values in combined.items()
        if (coefficient := math.fsum(values))
    )


def _local_masks(sites, locations):
    return _site_masks((locations[q], axis) for q, axis in sites)


def _hamiltonian_wires(hamiltonian):
    if hamiltonian is None:
        return set()
    return {q for term in hamiltonian.terms if term.coefficient for q, _ in _pauli_sites(term)}


def _local_decay(decay, locations):
    return {(locations[q], axis): value for (q, axis), value in decay.items()}


def _physical_sites(x, z, wires):
    return tuple(sorted((wires[q], axis) for q, axis in _sites(x, z)))


def _pauli_decay(rates, width, *, signed=False):
    if not isinstance(rates, Mapping):
        raise ValidationError("Provide jump rates keyed by (wire, axis).")
    exit_rates = {}
    for key, rate in rates.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValidationError("A jump rate needs a (wire, axis) key.")
        q, axis = key
        wire = integer(q, "jump wire")
        value = real(rate)
        if (
            wire >= width
            or not isinstance(axis, str)
            or axis not in ("X", "Y", "Z")
            or (not signed and value < 0)
        ):
            raise ValidationError(
                "Jump rates require valid wires and axes and nonnegative primal rates."
            )
        if value:
            for pauli in _AXES:
                if pauli != axis:
                    exit_rates.setdefault((wire, pauli), []).append(2 * value)
    try:
        decay = {key: math.fsum(values) for key, values in exit_rates.items()}
    except (OverflowError, ValueError) as exc:
        raise ValidationError("Lindblad rates exceed finite precision.") from exc
    if not all(map(math.isfinite, decay.values())):
        raise ValidationError("Lindblad rates exceed finite precision.")
    return decay


def _coherent_transitions(x, z, terms):
    for gx, gz, value in terms:
        if ((gx & z).bit_count() + (gz & x).bit_count()) & 1:
            yield gx ^ x, gz ^ z, 2 * value * _rotation_sign(gx, gz, x, z)


@dataclass(frozen=True)
class PauliLindbladEstimate:
    value: float
    standard_error: float
    samples: int
    jumps: int
    weight_bound: float
    backend: str = "python"
    workers: int = 1


@dataclass(frozen=True)
class PauliLindbladSensitivity:
    """Pauli expectation and its directional derivative on the admitted orbit."""

    value: float
    jvp: float
    orbit_states: int
    primal_states: int
    backend: str


class PauliLindbladPlan:
    """Hamiltonian Pauli terms and independent single-site Pauli jump channels.

    Each rate is the coefficient of `P rho P - rho` for its (wire, axis).
    The sparse Hamiltonian can contain interactions of any weight. The
    positivity test does not enumerate the full Pauli basis: for local Pauli
    jumps the three single-site inequalities per active wire are sufficient
    and necessary for a unit-weight parity-frame representation.
    """

    def __init__(
        self,
        hamiltonian: Hamiltonian | SparseHamiltonian,
        rates: Mapping[tuple[int, str], float],
        *,
        max_memory_mb: float | None = None,
    ):
        if not isinstance(hamiltonian, (Hamiltonian, SparseHamiltonian)):
            raise ValidationError("Provide a Pauli Hamiltonian.")
        if not isinstance(rates, Mapping):
            raise ValidationError("Provide jump rates keyed by (wire, axis).")
        self.num_qubits = hamiltonian.num_qubits
        self._memory = max_memory_mb
        exits = _pauli_decay(rates, self.num_qubits)
        # Work in the local support, never shift an integer by a logical
        # wire index or reserve memory proportional to the declared width.
        self._wires = tuple(sorted(_hamiltonian_wires(hamiltonian) | {q for q, _ in exits}))
        locations = {q: i for i, q in enumerate(self._wires)}
        self._word_bytes = (len(self._wires) + 7) // 8
        self._model_bytes = (
            (len(hamiltonian.terms) + len(rates)) * (512 + 2 * self._word_bytes)
            + sum(192 + (q.bit_length() + 7) // 8 for q in self._wires)
            + 192 * sum(len(_pauli_sites(term)) for term in hamiltonian.terms)
        )
        get_compute_kernel().admit(self._model_bytes, max_memory_mb, itemsize=1)
        self._hamiltonian = _hamiltonian_terms(hamiltonian, locations)
        self._decay = exits = _local_decay(exits, locations)
        demand = {}
        for x, z, value in self._hamiltonian:
            for q, axis in _sites(x, z):
                for other in _AXES:
                    if other != axis:
                        demand[(q, other)] = demand.get((q, other), 0.0) + 2 * abs(value)
        shortfall = {}
        for (q, axis), required in demand.items():
            shortfall[q] = max(shortfall.get(q, 0.0), required - exits.get((q, axis), 0.0))
        self._growth = math.fsum(shortfall.values())
        if not math.isfinite(self._growth) or not all(map(math.isfinite, exits.values())):
            raise ValidationError("Lindblad rates exceed finite precision.")
        self._rust_orbit_cache = None

    def _coordinates(self, extra_wires):
        # Append only new active wires; the compiled model's masks stay valid.
        extra = tuple(sorted(set(extra_wires).difference(self._wires)))
        wires = self._wires + extra
        return wires, {q: i for i, q in enumerate(wires)}

    def __getstate__(self):
        return {name: value for name, value in vars(self).items() if name != "_rust_orbit_cache"}

    def _prepare_rust_orbit(self, initial, limit):
        from ._rust import prepare_lindblad

        cached = getattr(self, "_rust_orbit_cache", None)
        if cached is not None and cached[0] == initial and cached[1].rows <= limit:
            return cached[1]
        self._rust_orbit_cache = None
        orbit = prepare_lindblad(self._hamiltonian, self._decay, initial, limit)
        if orbit is not None:
            self._rust_orbit_cache = initial, orbit
        return orbit

    @property
    def weight_growth_rate_bound(self) -> float:
        """Uniform bound on the positive Feynman–Kac potential."""
        return self._growth

    @property
    def diagonal_dominant(self) -> bool:
        """Whether every Pauli-parity path has unit weight."""
        return self._growth == 0.0

    def _row(self, x, z):
        jumps = []
        weights = []
        for px, pz, coefficient in _coherent_transitions(x, z, self._hamiltonian):
            jumps.append((px, pz, 1 if coefficient > 0 else -1))
            weights.append(abs(coefficient))
        coherent = math.fsum(weights)
        decay = math.fsum(self._decay.get(site, 0.0) for site in _sites(x, z))
        # Transfer equal positive mass to both parities at each target. This
        # cancels the negative rate and leaves decay minus outgoing mass for
        # the same-word parity flip. Any shortfall is the residual potential.
        flip = 0.5 * max(0.0, decay - coherent)
        if flip:
            jumps.append((x, z, -1))
            weights.append(flip)
        rates = np.cumsum(weights, dtype=float)
        return jumps, rates, max(0.0, coherent - decay)

    def _orbit(self, seed, limit, *, pack_limit=0):
        pack = pack_limit > 0
        if not limit or (not self._growth and not pack):
            return None, self._growth
        pending = [seed]
        positions = {seed: 0}
        offsets, targets, signs, cumulative, potential = [0], [], [], [], []
        worst = 0.0
        for x, z in pending:
            jumps, rates, growth = self._row(x, z)
            worst = max(worst, growth)
            if worst >= self._growth and not pack:
                return None, self._growth
            if len(rates) and not math.isfinite(rates[-1]):
                raise ResourceError("Jump intensity exceeds finite precision.")
            for px, pz, sign in jumps:
                label = px, pz
                if label not in positions:
                    if len(pending) == limit:
                        return None, self._growth
                    if pack and len(pending) == pack_limit:
                        pack = False
                        offsets.clear()
                        targets.clear()
                        signs.clear()
                        cumulative.clear()
                        potential.clear()
                        if worst >= self._growth:
                            return None, self._growth
                    positions[label] = len(pending)
                    pending.append(label)
                if pack:
                    targets.append(positions[label])
                    signs.append(sign)
            if pack:
                offsets.append(len(targets))
                cumulative.extend(rates)
                potential.append(growth)
        orbit = (
            PauliOrbit(
                tuple(pending),
                np.asarray(offsets, dtype=np.uintp),
                np.asarray(targets, dtype=np.uintp),
                np.asarray(signs, dtype=np.int8),
                np.asarray(cumulative, dtype=np.float64),
                np.asarray(potential, dtype=np.float64),
            )
            if pack
            else None
        )
        return orbit, worst

    def value_and_jvp(
        self,
        observable: PauliString | SparsePauliString,
        time: float,
        *,
        hamiltonian_tangent: Hamiltonian | SparseHamiltonian | None = None,
        rate_tangents: Mapping[tuple[int, str], float] | None = None,
        time_tangent: float = 0.0,
        initial_expectation: Callable[[SparsePauliString], float] | None = None,
        initial_mps=None,
        max_orbit_states: int | None = None,
        max_work: int | None = None,
        backend: Literal["auto", "rust", "python"] = "auto",
    ) -> PauliLindbladSensitivity:
        """Differentiate a static Lindblad expectation in one parameter direction.

        The closed Pauli graph includes the primal orbit and the words reachable
        after one tangent insertion. A sparse Fréchet action differentiates the
        evolution without sampling trajectories or building a density matrix.
        Rate tangents are signed derivatives of the local jump coefficients.
        Supply a qubit TensorTrainState to contract the required initial Pauli
        moments in one batch.
        Budgets apply to construction and the sparse exponential action.
        """
        from ._lindblad_sensitivity import value_and_jvp

        return value_and_jvp(
            self,
            observable,
            time,
            hamiltonian_tangent,
            rate_tangents,
            time_tangent,
            initial_expectation,
            initial_mps,
            max_orbit_states,
            max_work,
            backend,
        )

    def estimate(
        self,
        observable: PauliString | SparsePauliString,
        time: float,
        *,
        samples: int,
        initial_expectation: Callable[[SparsePauliString], float] | None = None,
        initial_mps=None,
        seed: int | None = None,
        max_weight: float = 100.0,
        max_jumps: int = 5_000_000,
        max_orbit_states: int | None = None,
        backend: Literal["auto", "python", "rust", "triton"] = "auto",
        workers: int | None = None,
        device: str | None = None,
    ) -> PauliLindbladEstimate:
        """Estimate a Pauli expectation with Gillespie waiting times.

        The default initial state is all-zero. For other states, pass a
        callable giving exact expectations of unit-coefficient Pauli words or
        a qubit TensorTrainState whose moments are evaluated without a dense state.
        Below the positivity threshold, weighted paths remain unbiased in
        exact arithmetic. If the observable's reachable orbit fits
        the working-memory budget, it supplies a tighter weight bound. An
        explicit max_orbit_states further limits that search; zero uses the
        global bound directly. Weight and jump limits
        raise before returning a clipped estimate.

        Auto uses Rust when the reachable orbit fits the budgets. A compiled
        backend evaluates an initial expectation once per reachable word.
        Pin both the backend and seed for a stable individual sample stream.
        Rust uses the CPUs available to the process by default. Set workers to
        override that limit. Small sample batches share a single shard.
        Select Triton by requesting a CUDA device or backend="triton".
        """
        if not isinstance(observable, (PauliString, SparsePauliString)):
            raise ValidationError("Provide a single Pauli observable.")
        width = getattr(observable, "num_qubits", None)
        if width is None:
            width = len(observable.paulis)
        if width != self.num_qubits:
            raise ValidationError("Observable and Hamiltonian widths must match.")
        if initial_expectation is not None and not callable(initial_expectation):
            raise ValidationError("initial_expectation must be callable.")
        duration, weight_limit = real(time), real(max_weight)
        count = integer(samples, "samples", 2)
        jump_limit = integer(max_jumps, "max_jumps", 1)
        orbit_limit = (
            None if max_orbit_states is None else integer(max_orbit_states, "max_orbit_states")
        )
        workers = 0 if workers is None else integer(workers, "workers", 1)
        if workers > np.iinfo(np.uintp).max:
            raise ValidationError("workers exceeds the platform integer range.")
        if backend not in ("auto", "python", "rust", "triton"):
            raise ValidationError("backend must be 'auto', 'python', 'rust', or 'triton'.")
        if device is not None and backend in ("python", "rust"):
            raise ValidationError("device is only supported by the Triton trajectory backend.")
        use_triton = backend == "triton" or device is not None
        if (use_triton or backend == "python") and workers:
            raise ValidationError("workers controls the Rust CPU backend.")
        if duration < 0 or weight_limit < 1:
            raise ValidationError("Require nonnegative time and a weight budget of at least one.")
        observable_sites = _pauli_sites(observable)
        wires, locations = self._coordinates(q for q, _ in observable_sites)
        word_bytes = (len(wires) + 7) // 8
        readout = None
        budget = get_compute_kernel()._prepare_budget(self._memory).max_bytes
        available = budget - self._model_bytes - sum(192 + (q.bit_length() + 7) // 8 for q in wires)
        if initial_mps is not None:
            from ._lindblad_mps import InitialMPS

            if initial_expectation is not None:
                raise ValidationError("Supply only one initial expectation source.")
            readout = InitialMPS(initial_mps, width, available, orbit_limit, wires=wires)
            available = readout.available
        if not observable_sites or not observable.coefficient:
            return PauliLindbladEstimate(observable.coefficient, 0.0, count, 0, 1.0)

        native = None
        gpu = None
        if duration and use_triton:
            try:
                from ._lindblad_triton import cuda_device
            except ImportError as exc:
                raise MissingDependencyError(
                    "Install openqml[gpu] for Triton trajectories."
                ) from exc
            gpu = cuda_device(device)
        if duration and backend != "python":
            from ._rust import lindblad_kernel

            native = lindblad_kernel()
            if native is None and backend == "rust":
                raise MissingDependencyError("This OpenQML build has no Rust trajectory kernel.")

        moments_cache = {}
        entry_bytes = 256 + 2 * word_bytes
        cache_limit = max(0, available) // (8 * entry_bytes) if readout else 0
        if orbit_limit is not None:
            cache_limit = min(cache_limit, orbit_limit)
        available -= cache_limit * entry_bytes

        def terminal(x, z):
            if readout is not None:
                key = x, z
                if key not in moments_cache:
                    value = float(readout.read((key,))[0][0])
                    if cache_limit:
                        if len(moments_cache) >= cache_limit:
                            moments_cache.clear()
                        moments_cache[key] = value
                    return value
                return moments_cache[key]
            if initial_expectation is None:
                return float(x == 0)
            word = SparsePauliString(self.num_qubits, _physical_sites(x, z, wires))
            moment = real(initial_expectation(word))
            if abs(moment) > 1:
                raise ValidationError("Initial Pauli expectations must lie in [-1, 1].")
            return moment

        x0, z0 = _local_masks(observable_sites, locations)
        row_bytes = (len(self._hamiltonian) + 1) * (196 + 2 * word_bytes)
        if readout is not None and duration == 0:
            value = observable.coefficient * terminal(x0, z0)
            return PauliLindbladEstimate(value, 0.0, count, 0, 1.0)
        if duration and available < row_bytes:
            raise ResourceError("Lindblad trajectory workspace exceeds max_memory_mb.")
        capacity = max(0, available - row_bytes) // (224 + 2 * word_bytes)
        orbit_limit = capacity if orbit_limit is None else min(orbit_limit, capacity)
        table_limit = min(orbit_limit, available // (4 * row_bytes + 256), np.iinfo(np.uintp).max)
        can_pack = (
            (native is not None or gpu is not None)
            and table_limit > 0
            and max(count, jump_limit) <= np.iinfo(np.int64 if gpu is not None else np.uint64).max
        )
        orbit, growth = None, 0.0
        if duration:
            initial = x0, z0
            if native is not None and can_pack:
                orbit = self._prepare_rust_orbit(initial, table_limit)
                growth = orbit.growth if orbit is not None else self._growth
            elif gpu is not None and can_pack:
                orbit, growth = self._orbit(initial, table_limit, pack_limit=table_limit)
            if orbit is None and (backend == "rust" or gpu is not None):
                selected = "Triton" if gpu is not None else "Rust"
                raise ResourceError(
                    f"{selected} trajectories need a closed orbit within the supplied budgets."
                )
            if orbit is None and (not can_pack or table_limit < orbit_limit):
                _, growth = self._orbit(initial, orbit_limit)
        log_bound = growth * duration
        if log_bound > math.log(weight_limit):
            raise ResourceError("Lindblad trajectory weight may exceed max_weight.")
        bound = math.exp(log_bound)
        if not math.isfinite(abs(observable.coefficient) * bound):
            raise ResourceError("Weighted observable exceeds finite precision.")
        rng = np.random.default_rng(seed)
        scale = observable.coefficient * bound
        if orbit is not None:
            moments = None
            if readout is not None:
                labels = orbit.labels if isinstance(orbit, PauliOrbit) else tuple(orbit.labels())
                moments = readout.read(labels)[0]
            elif initial_expectation is not None:
                moments = orbit.moments(terminal)
            elif gpu is not None:
                moments = orbit.moments()
            raw_seed = int(rng.bit_generator.random_raw())
            if gpu is not None:
                from ._lindblad_triton import sample_orbit

                mean, error, jumps = sample_orbit(
                    orbit,
                    moments,
                    time=duration,
                    log_bound=log_bound,
                    samples=count,
                    max_jumps=jump_limit,
                    seed=raw_seed,
                    workspace=available,
                    device=gpu,
                )
                return PauliLindbladEstimate(
                    scale * mean, abs(scale) * error, count, jumps, bound, "triton", 0
                )
            from ._rust import lindblad_estimate

            mean, error, jumps, active_workers = lindblad_estimate(
                native,
                orbit,
                moments,
                duration=duration,
                log_bound=log_bound,
                count=count,
                limit=jump_limit,
                seed=raw_seed,
                workers=workers,
            )
            return PauliLindbladEstimate(
                scale * mean, abs(scale) * error, count, jumps, bound, "rust", active_workers
            )
        # Cap the cache by memory and evict together if dynamics explores a new region.
        cache_size = max(1, available // (2 * row_bytes))
        rows = {}
        total_jumps = 0
        mean = m2 = 0.0
        for index in range(1, count + 1):
            x, z, sign = x0, z0, 1
            remaining, log_weight = duration, 0.0
            while remaining > 0:
                key = (x, z)
                row = rows.get(key)
                if row is None:
                    row = self._row(x, z)
                    if len(rows) == cache_size:
                        rows.clear()
                    rows[key] = row
                jumps, rates, growth = row
                if not len(rates):
                    break
                rate = float(rates[-1])
                if not math.isfinite(rate):
                    raise ResourceError("Jump intensity exceeds finite precision.")
                wait = rng.exponential() / rate
                log_weight += growth * min(wait, remaining)
                if wait >= remaining:
                    break
                remaining -= wait
                total_jumps += 1
                if total_jumps > jump_limit:
                    raise ResourceError("Lindblad trajectories exceed max_jumps.")
                pick = min(len(jumps) - 1, rates.searchsorted(rng.random() * rate, side="right"))
                x, z, phase = jumps[pick]
                sign *= phase

            value = sign * (math.exp(log_weight) / bound) * terminal(x, z)
            delta = value - mean
            mean += delta / index
            m2 += delta * (value - mean)
        error = abs(scale) * math.sqrt(max(0.0, m2) / (count - 1) / count)
        return PauliLindbladEstimate(scale * mean, error, count, total_jumps, bound)
