"""Workload-level time, price and statistical-error admission without cloud probes.

Profiles are supplied by the resource owner, or by a read-only quote callback.
They describe a compiled workload, not advertised hardware peak throughput.
Predictions and observed wall times are deliberately separate.
"""

import math
import time
from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass
from threading import RLock

from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import _pauli_sites, _pauli_terms
from ..ir.parameters import real


@dataclass(frozen=True)
class TrainingWorkload:
    """Forecast a sequence of dependent optimizer steps.

    batch_size is the total circuit rows per step (None uses the actual batch).
    gradient_evaluations counts shifted circuits per row, not parameter names.
    Classical optimizer/NN work is included but never submitted by this object.
    """

    batch_size: int | None = None
    steps: int = 1
    gradient_evaluations: int = 0
    native_gradient_evaluations: int | None = None
    native_devices: tuple = ("CPU", "GPU")
    submission_batch_size: int | None = None
    microbatch_size: int | None = None
    gradient_chunk_size: int | None = None
    execution_batches: tuple | None = None
    classical_seconds_per_step: float = 0
    classical_cost_per_step: float = 0
    joint_primal_gradient: bool = False

    def __post_init__(self):
        if type(self.joint_primal_gradient) is not bool:
            raise ValidationError("joint_primal_gradient must be a boolean.")
        if self.batch_size is not None:
            object.__setattr__(self, "batch_size", integer(self.batch_size, "batch_size", 1))
        object.__setattr__(self, "steps", integer(self.steps, "steps", 1))
        object.__setattr__(
            self,
            "gradient_evaluations",
            integer(self.gradient_evaluations, "gradient_evaluations", 0),
        )
        if self.native_gradient_evaluations is not None:
            object.__setattr__(
                self,
                "native_gradient_evaluations",
                integer(self.native_gradient_evaluations, "native_gradient_evaluations", 0),
            )
        devices = tuple(self.native_devices)
        if any(device not in {"CPU", "GPU"} for device in devices):
            raise ValidationError("Native gradient devices must be CPU/GPU.")
        object.__setattr__(self, "native_devices", devices)
        if self.submission_batch_size is not None:
            object.__setattr__(
                self,
                "submission_batch_size",
                integer(self.submission_batch_size, "submission_batch_size", 1),
            )
        for name in ("microbatch_size", "gradient_chunk_size"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        if self.execution_batches is not None:
            batches = tuple(integer(v, "execution batch rows", 1) for v in self.execution_batches)
            if not batches:
                raise ValidationError(
                    "execution_batches must describe at least one nonempty batch."
                )
            if self.batch_size is not None and sum(batches) != self.batch_size:
                raise ValidationError("execution_batches must sum to batch_size.")
            object.__setattr__(self, "execution_batches", batches)
        for name in ("classical_seconds_per_step", "classical_cost_per_step"):
            value = real(getattr(self, name))
            if value < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, value)

    @classmethod
    def parameter_shift(cls, circuit, observables, *, parameters=None, **kwargs):
        from ..autodiff.gradients import ShiftPlan

        # Explicit local planning does not dispatch a primal or cloud request.
        plan = ShiftPlan(circuit, observables, parameters=parameters, backend="numpy")
        return cls(gradient_evaluations=plan.shift_evaluations, **kwargs)


@dataclass(frozen=True)
class SchedulingPolicy:
    """Hard constraints plus an augmented Chebyshev preference on the Pareto set.

    All prices must use the same caller-selected currency. RMSE is a readout
    forecast, not a bound on final training quality or a noise certificate.
    """

    max_cost: float | None = None
    max_seconds: float | None = None
    max_rmse: float | None = None
    time_weight: float = 1
    cost_weight: float = 0
    error_weight: float = 0
    risk_sigma: float = 2
    require_profiles: bool = False
    currency: str = "USD"

    def __post_init__(self):
        for name in ("max_cost", "max_seconds", "max_rmse"):
            value = getattr(self, name)
            if value is not None:
                value = real(value)
                if value < 0:
                    raise ValidationError(f"{name} must be nonnegative.")
                object.__setattr__(self, name, value)
        for name in ("time_weight", "cost_weight", "error_weight", "risk_sigma"):
            value = real(getattr(self, name))
            if value < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, value)
        if not self.time_weight + self.cost_weight + self.error_weight:
            raise ValidationError("At least one scheduling weight must be positive.")
        if type(self.require_profiles) is not bool:
            raise ValidationError("require_profiles must be a boolean.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValidationError("currency must be a nonempty label.")


@dataclass(frozen=True)
class ExecutionProfile:
    """A quote for this circuit family, ISA, readouts and provider configuration.

    Queue/latency apply per job wave. Circuit and shot times apply per row;
    shot prices apply to each physical shot, including mitigation overhead.
    noise_bias/variance describe a normalized readout; coefficient norms scale
    them. A callback can supply tighter compiled, layout-aware values.
    """

    circuit_seconds: float
    queue_seconds: float | None = None
    latency_seconds: float = 0
    shot_seconds: float = 0
    cost_per_second: float | None = None
    cost_per_job: float = 0
    cost_per_circuit: float = 0
    cost_per_shot: float = 0
    noise_bias: float | None = None
    variance: float = 1
    shots: int = 1024
    min_shots: int = 1
    max_shots: int = 1_000_000
    max_batch_size: int = 64
    concurrency: int = 1
    measurement_groups: int | None = None
    mitigation_overhead: float = 1
    relative_uncertainty: float = 0.25
    observed_at: float | None = None
    valid_for_seconds: float = 300
    source: str = "declared"
    currency: str = "USD"

    def __post_init__(self):
        for name in (
            "circuit_seconds",
            "queue_seconds",
            "latency_seconds",
            "shot_seconds",
            "cost_per_second",
            "cost_per_job",
            "cost_per_circuit",
            "cost_per_shot",
            "noise_bias",
            "variance",
            "relative_uncertainty",
            "valid_for_seconds",
        ):
            value = getattr(self, name)
            if value is None and name in {"queue_seconds", "cost_per_second", "noise_bias"}:
                continue
            if real(value) < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, real(value))
        if real(self.mitigation_overhead) < 1:
            raise ValidationError("mitigation_overhead must be at least one.")
        object.__setattr__(self, "mitigation_overhead", real(self.mitigation_overhead))
        for name in (
            "shots",
            "min_shots",
            "max_shots",
            "max_batch_size",
            "concurrency",
        ):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        if self.measurement_groups is not None:
            object.__setattr__(
                self,
                "measurement_groups",
                integer(self.measurement_groups, "measurement_groups", 1),
            )
        if not self.min_shots <= self.shots <= self.max_shots:
            raise ValidationError("Profile shots must lie within min_shots/max_shots.")
        if self.observed_at is not None:
            value = real(self.observed_at)
            if value < 0:
                raise ValidationError("observed_at must be a nonnegative Unix timestamp.")
            object.__setattr__(self, "observed_at", value)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValidationError("A profile source is required.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValidationError("A currency label is required.")

    def check_fresh(self, now=None):
        current = time.time() if now is None else real(now)
        if self.observed_at is not None:
            age = current - self.observed_at
            if age < -1 or age > self.valid_for_seconds:
                raise ResourceError("Execution profile is stale or has a future timestamp.")


@dataclass(frozen=True)
class SchedulingRequest:
    circuits: tuple
    observables: tuple
    task: str
    options: object
    workload: TrainingWorkload
    shots: int | None = None

    def __post_init__(self):
        if self.shots is not None:
            object.__setattr__(self, "shots", integer(self.shots, "shots", 1))


@dataclass(frozen=True)
class ExecutionCost:
    seconds: float
    upper_seconds: float
    cost: float
    upper_cost: float
    estimated_rmse: float
    shots: int
    physical_shots: int
    circuit_evaluations: int
    provider_jobs: int
    source: str
    observations: int = 0
    pricing_known: bool = True
    queue_known: bool = True
    noise_known: bool = True

    def to_dict(self):
        return asdict(self)


def _norm(observables):
    return max((sum(abs(t.coefficient) for t in _pauli_terms(o)) for o in observables), default=1)


def estimate_cost(profile, request, policy, *, exact=False, adjustable_shots=False):
    profile.check_fresh()
    try:
        return _estimate_cost(profile, request, policy, exact, adjustable_shots)
    except OverflowError as exc:
        raise ResourceError("Execution forecast exceeds finite precision.") from exc


def _estimate_cost(profile, request, policy, exact, adjustable_shots):
    norm = _norm(request.observables)
    if profile.currency != policy.currency:
        raise ResourceError("Profile currency differs from policy currency.")
    if (policy.max_cost is not None or policy.cost_weight) and profile.cost_per_second is None:
        raise ResourceError("Cost-constrained scheduling requires explicit pricing.")
    if policy.max_rmse is not None and not exact and profile.noise_bias is None:
        raise ResourceError("Quality-constrained scheduling requires a noise estimate.")
    bias = 0 if exact else norm * (profile.noise_bias or 0)
    variance = 0 if exact else norm * norm * profile.variance
    shots = (
        0
        if exact
        else integer(profile.shots if request.shots is None else request.shots, "shots", 1)
    )
    if not exact and request.shots is None and policy.max_rmse is not None:
        slack = policy.max_rmse**2 - bias**2
        if slack <= 0 and (variance or bias > policy.max_rmse):
            raise ResourceError("Noise bias cannot meet max_rmse by adding shots.")
        ratio = variance / slack if variance else 0
        if not math.isfinite(ratio) or math.nextafter(ratio, -math.inf) > profile.max_shots:
            raise ResourceError("Required shots exceed the provider's configured shot range.")
        needed = max(profile.min_shots, math.ceil(math.nextafter(ratio, -math.inf)))
        if (
            needed < profile.max_shots
            and variance
            and math.sqrt(bias**2 + variance / needed) > (math.nextafter(policy.max_rmse, math.inf))
        ):
            needed += 1
        if adjustable_shots:
            shots = needed
        elif shots < needed:
            raise ResourceError(
                "Configured shots cannot meet max_rmse; backend cannot adjust shots."
            )
    if not exact and not profile.min_shots <= shots <= profile.max_shots:
        raise ResourceError("Required shots exceed the provider's configured shot range.")
    rmse = math.sqrt(bias**2 + (variance / shots if shots else 0))
    totals = [0] * 5
    for _, repeats, phase in _execution_phases(profile, request, exact, shots):
        for i, value in enumerate(phase):
            totals[i] += value * repeats
    wall, cost, count, physical, jobs = totals
    work = request.workload
    wall += work.steps * work.classical_seconds_per_step
    cost += work.steps * work.classical_cost_per_step
    margin = 1 + policy.risk_sigma * profile.relative_uncertainty
    result = ExecutionCost(
        wall,
        wall * margin,
        cost,
        cost * margin,
        rmse,
        shots,
        physical,
        count,
        jobs,
        profile.source,
        pricing_known=profile.cost_per_second is not None,
        queue_known=profile.queue_seconds is not None,
        noise_known=exact or profile.noise_bias is not None,
    )
    if not all(
        math.isfinite(value)
        for value in (wall, cost, rmse, result.upper_seconds, result.upper_cost)
    ):
        raise ResourceError("Execution forecast exceeds finite precision.")
    return result


def _execution_phases(profile, request, exact, shots):
    work = request.workload
    rows = max(len(request.circuits), work.batch_size or 0)
    groups = 1
    if not exact and request.task == "expectations":
        groups = profile.measurement_groups
        if groups is None:
            words = {
                sites
                for obs in request.observables
                for term in _pauli_terms(obs)
                if term.coefficient and (sites := _pauli_sites(term))
            }
            bases = []
            for sites in sorted(words, key=lambda word: (-len(word), word)):
                for basis in bases:
                    if all(basis.get(wire, axis) == axis for wire, axis in sites):
                        basis.update(sites)
                        break
                else:
                    bases.append(dict(sites))
            groups = max(1, len(bases))

    def provider_phase(count):
        physical = math.ceil(count * groups * shots * profile.mitigation_overhead)
        # All optimizer steps are sequential. Only jobs within a phase may
        # overlap, and a partial final wave cannot borrow future step work.
        batch_size = profile.max_batch_size
        jobs = math.ceil(count / batch_size)
        full, tail = divmod(count, batch_size)
        load = math.ceil(full / profile.concurrency) * batch_size
        if tail and full % profile.concurrency == 0:
            load += tail
        waves = math.ceil(jobs / profile.concurrency)
        active = (
            load
            * groups
            * (profile.circuit_seconds + shots * profile.shot_seconds * profile.mitigation_overhead)
        )
        wall = waves * ((profile.queue_seconds or 0) + profile.latency_seconds) + active
        # Billing may charge total device seconds even when jobs overlap.
        device_seconds = (
            count
            * groups
            * (profile.circuit_seconds + shots * profile.shot_seconds * profile.mitigation_overhead)
        )
        cost = (
            jobs * profile.cost_per_job
            + count * groups * profile.cost_per_circuit
            + physical * profile.cost_per_shot
            + device_seconds * (profile.cost_per_second or 0)
        )
        return wall, cost, count * groups, physical, jobs

    gradient_count = (
        work.native_gradient_evaluations
        if exact and work.native_gradient_evaluations is not None
        else work.gradient_evaluations
    )
    if work.execution_batches is not None:
        segments = tuple(Counter(work.execution_batches).items())
    elif work.microbatch_size is None:
        segments = ((rows, 1),)
    else:
        full, tail = divmod(rows, work.microbatch_size)
        segments = ((work.microbatch_size, full), (tail, int(tail != 0)))
    batches = Counter()
    for size, repeats in segments:
        if not repeats:
            continue
        if work.joint_primal_gradient:
            phases = ((size * (1 + gradient_count), work.gradient_chunk_size),)
        else:
            phases = ((size, None), (size * gradient_count, work.gradient_chunk_size))
        for count, chunk in phases:
            if count:
                client = min(count, work.submission_batch_size or count, chunk or count)
                full, tail = divmod(count, client)
                batches[client] += full * repeats * work.steps
                if tail:
                    batches[tail] += repeats * work.steps
    return ((rows, repeats, provider_phase(rows)) for rows, repeats in batches.items())


def check_cost(cost, policy):
    for name, value in (
        ("max_cost", cost.upper_cost),
        ("max_seconds", cost.upper_seconds),
        ("max_rmse", cost.estimated_rmse),
    ):
        limit = getattr(policy, name)
        if not math.isfinite(value) or value < 0:
            raise ResourceError(f"Forecast for {name} must be finite and nonnegative.")
        allowed = (
            math.nextafter(limit, math.inf) if name == "max_rmse" and limit is not None else limit
        )
        if allowed is not None and value > allowed:
            raise ResourceError(f"Forecast exceeds {name}: {value:g} > {limit:g}.")


def select_cost(costs, policy):
    """Exact Pareto enumeration over the (usually small) available device set."""
    eligible = []
    for i, cost in enumerate(costs):
        try:
            check_cost(cost, policy)
        except ResourceError:
            continue
        eligible.append(i)
    if not eligible:
        raise ResourceError("No finite forecast satisfies the scheduling constraints.")
    values = {
        i: (costs[i].upper_seconds, costs[i].upper_cost, costs[i].estimated_rmse) for i in eligible
    }
    frontier = [
        i
        for i, x in values.items()
        if not any(
            all(a <= b for a, b in zip(y, x, strict=True))
            and any(a < b for a, b in zip(y, x, strict=True))
            for y in values.values()
        )
    ]
    weights = (policy.time_weight, policy.cost_weight, policy.error_weight)
    scale = max(weights) or 1
    references = (policy.max_seconds or 1, policy.max_cost or 1, policy.max_rmse or 1)

    def score(i):
        v = [(w / scale) * (values[i][k] / references[k]) for k, w in enumerate(weights)]
        return max(v) + 1e-6 * sum(v), i

    ranked = tuple(sorted(frontier, key=score))
    return ranked[0], ranked


class BudgetLedger:
    """Atomic admission of quoted spending across concurrent submitted calls.

    A failed or cancelled provider request retains its reservation because a
    failure does not establish that it was free. Reconcile only from billing.
    """

    def __init__(self, limit):
        self.limit = real(limit)
        if self.limit < 0:
            raise ValidationError("Budget limit must be nonnegative.")
        self._reserved, self._lock = 0.0, RLock()

    @property
    def reserved(self):
        with self._lock:
            return self._reserved

    def reserve(self, cost):
        value = real(cost)
        with self._lock:
            if value < 0 or self._reserved + value > self.limit:
                raise ResourceError("Session spending budget would be exceeded.")
            self._reserved += value

    def _release_unsubmitted(self, cost):
        value = real(cost)
        if value < 0:
            raise ValidationError("Released cost must be nonnegative.")
        with self._lock:
            self._reserved = max(0.0, self._reserved - value)

    def __getstate__(self):
        return self.limit, self.reserved

    def __setstate__(self, state):
        self.__init__(state[0])
        reserved = real(state[1])
        if reserved < 0:
            raise ValidationError("Reserved budget must be nonnegative.")
        self._reserved = reserved


class ExecutionFeedback:
    """Bounded recent residual calibration; never submits calibration jobs.

    The empirical upper residual is a conservative ranking aid. Changing queue
    regimes violate exchangeability, so it is not a guaranteed confidence bound.
    """

    def __init__(self, capacity=128, window=64, max_age_seconds=900):
        self.capacity = integer(capacity, "capacity", 1)
        self.window = integer(window, "window", 1)
        self.max_age_seconds = real(max_age_seconds)
        if self.max_age_seconds <= 0:
            raise ValidationError("max_age_seconds must be positive.")
        self._rows, self._lock = OrderedDict(), RLock()

    def observe(self, key, predicted_seconds, elapsed_seconds):
        predicted, elapsed = real(predicted_seconds), real(elapsed_seconds)
        if predicted <= 0 or elapsed < 0:
            return
        ratio = elapsed / predicted
        if not math.isfinite(ratio):
            return
        with self._lock:
            rows = self._rows.setdefault(key, deque(maxlen=self.window))
            rows.append((time.monotonic(), ratio))
            self._rows.move_to_end(key)
            while len(self._rows) > self.capacity:
                self._rows.popitem(last=False)

    def correction(self, key):
        with self._lock:
            rows = self._rows.get(key, ())
            now = time.monotonic()
            ratios = sorted(r for t, r in rows if now - t <= self.max_age_seconds)
        if not ratios:
            return 1.0, 1.0, 0
        median = ratios[len(ratios) // 2]
        upper = ratios[min(len(ratios) - 1, math.ceil(0.95 * (len(ratios) + 1)) - 1)]
        return median, max(median, upper, 1.0), len(ratios)

    def __getstate__(self):
        with self._lock:
            now = time.monotonic()
            return (
                self.capacity,
                self.window,
                self.max_age_seconds,
                tuple(
                    (key, tuple((now - t, ratio) for t, ratio in rows))
                    for key, rows in self._rows.items()
                ),
                time.time(),
            )

    def __setstate__(self, state):
        self.__init__(*state[:3])
        if len(state) == 5:
            now, elapsed = time.monotonic(), max(0.0, time.time() - state[4])
            rows = (
                (key, ((now - age - elapsed, ratio) for age, ratio in entries))
                for key, entries in state[3]
            )
        else:
            rows = state[3]
        self._rows.update((key, deque(entries, maxlen=self.window)) for key, entries in rows)
        while len(self._rows) > self.capacity:
            self._rows.popitem(last=False)
