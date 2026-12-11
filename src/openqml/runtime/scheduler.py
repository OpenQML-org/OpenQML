"""Capability admission and cost-aware dispatch before submitting work."""

import hashlib
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from numbers import Integral
from types import MappingProxyType

from ..compute.kernel import compute_operation, get_compute_kernel, memory_budget
from ..errors import (
    BackendError,
    ConversionError,
    MissingDependencyError,
    ResourceError,
    ValidationError,
    _as_tuple,
)
from ._validation import (
    validate_density,
    validate_expectations,
    validate_shots,
    validate_state,
    validate_states,
)
from .backends import BackendCapabilities, ExecutionOptions
from .costs import (
    BudgetLedger,
    ExecutionFeedback,
    ExecutionProfile,
    SchedulingPolicy,
    SchedulingRequest,
    TrainingWorkload,
    _execution_phases,
    check_cost,
    estimate_cost,
    select_cost,
)
from .recovery import (
    BackendUnavailableError,
    CircuitBreaker,
    PendingBatch,
    RecoveryPolicy,
    recovery_context,
)

_LOGGER = logging.getLogger(__name__)

__all__ = (
    "BackendCapabilities",
    "BudgetLedger",
    "CircuitBreaker",
    "CostAwareBackend",
    "DispatchCandidate",
    "DispatchPlan",
    "ExecutionFeedback",
    "ExecutionOptions",
    "ExecutionProfile",
    "PendingBatch",
    "PriorityBackend",
    "QPUBackend",
    "RecoveryPolicy",
    "SchedulingPolicy",
    "SchedulingRequest",
    "TrainingWorkload",
    "configure_runtime",
    "register_qpu_backend",
    "resolve_backend",
    "runtime_context",
)

_RUNTIME_CONTEXT = ContextVar("openqml_runtime_backend", default=None)
_UNSET = object()


_GPU_DEGRADATION_MARKERS = (
    "out of memory",
    "cuda",
    "cudnn",
    "cublas",
    "custatevec",
    "hip",
    "gpu",
    "triton",
    "invalid device",
    "device-side assert",
    "allocator",
)


def _is_gpu_degradation_error(exc, *, _seen=None):
    """Return True if exc, its cause chain, or a failed PendingBatch indicates GPU degradation."""
    seen = set() if _seen is None else _seen
    cur = exc
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, (MemoryError, ResourceError, BackendUnavailableError)):
            return True
        if type(cur).__name__ in {"OutOfMemoryError", "AcceleratorError"}:
            return True
        if isinstance(cur, (RuntimeError, OSError)):
            msg = str(cur).lower()
            if any(marker in msg for marker in _GPU_DEGRADATION_MARKERS):
                return True
        pending = getattr(cur, "pending", None)
        failures = getattr(pending, "failures", None)
        if isinstance(failures, dict) and failures:
            if all(_is_gpu_degradation_error(sub_exc, _seen=seen) for sub_exc in failures.values()):
                return True
        cur = (
            cur.__cause__
            if cur.__cause__ is not None or cur.__suppress_context__
            else cur.__context__
        )
    return False


def _release_gpu_memory():
    """Best-effort release of cached GPU memory before CPU degradation."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        cuda = getattr(torch, "cuda", None)
        if (
            cuda is not None
            and callable(getattr(cuda, "is_available", None))
            and cuda.is_available()
        ):
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
    except Exception as exc:
        _LOGGER.debug("Failed to release cached CUDA memory before CPU degradation: %s", exc)


def _preflight(device, check):
    """Classify remote availability/quote or local GPU preflight failures before any billable
    call.
    """
    try:
        return check()
    except Exception as exc:
        recovery = getattr(device, "recovery", None)
        if device.capabilities.device_type == "QPU" and (
            isinstance(exc, (BackendError, OSError))
            or (recovery or RecoveryPolicy()).transient(exc)
        ):
            raise BackendUnavailableError(
                f"Provider {device.name!r} preflight failed: {exc}"
            ) from exc
        if device.capabilities.device_type == "GPU" and isinstance(
            exc, (MemoryError, OSError, RuntimeError, BackendError)
        ):
            raise BackendUnavailableError(f"GPU {device.name!r} preflight failed: {exc}") from exc
        raise


def _dispatch_readouts(observables, circuits, task):
    from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString
    from ..sim.batch import _observables

    if isinstance(
        observables, (str, Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString)
    ):
        observables = (observables,)
    values = _as_tuple(observables, "observables")
    return (
        _observables(values, circuits, allow_sparse=True)
        if values and task == "expectations"
        else values
    )


@dataclass(frozen=True)
class DispatchCandidate:
    backend: str
    device: str
    eligible: bool
    reason: str
    estimate: dict | None = None


@dataclass(frozen=True)
class DispatchPlan:
    backend: str
    device: str
    task: str
    candidates: tuple[DispatchCandidate, ...]
    _backend: object = field(repr=False, compare=False)
    decision: str = "hardware_priority"
    pareto_backends: tuple[str, ...] = ()

    def to_dict(self):
        return {
            "backend": self.backend,
            "device": self.device,
            "task": self.task,
            "candidates": [asdict(c) for c in self.candidates],
            "decision": self.decision,
            "pareto_backends": list(self.pareto_backends),
        }


@dataclass(frozen=True)
class QPUBackend:
    """Mark an explicitly configured provider as hardware eligible for auto.

    No credentials or cloud devices are discovered. available is a boolean or a
    caller-owned zero-argument availability check; it must not submit jobs.
    Provider execution errors propagate and are never retried on another device.
    """

    backend: object
    available: object = True
    execution_profile: object = None
    recovery: RecoveryPolicy = field(default_factory=RecoveryPolicy)
    _breaker: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        from .backends import _validate_backend

        _validate_backend(self.backend)
        if type(self.available) is not bool and not callable(self.available):
            raise ValidationError("QPU availability must be a boolean or callable.")
        if not isinstance(self.recovery, RecoveryPolicy):
            raise ValidationError("recovery must be RecoveryPolicy.")
        if self._breaker is None:
            object.__setattr__(self, "_breaker", CircuitBreaker(self.recovery))

    @property
    def name(self):
        return self.backend.name

    @property
    def capabilities(self):
        return replace(self.backend.capabilities, device_type="QPU")

    def is_available(self):
        if not self._breaker.available():
            return False
        value = self.available() if callable(self.available) else self.available
        if type(value) is not bool:
            raise ValidationError("QPU availability checks must return a boolean.")
        return value

    def _validate_sync_result(self, name, result, args, kwargs):
        if name == "expectations_batch":
            circuits = args[0] if len(args) > 0 else kwargs.get("circuits")
            observables = args[1] if len(args) > 1 else kwargs.get("observables")
            if circuits is not None and observables is not None:
                return validate_expectations(
                    result,
                    len(circuits),
                    observables,
                    bounded=self.capabilities.bounded_expectations,
                )
        elif name == "run":
            circuit = args[0] if len(args) > 0 else kwargs.get("circuit")
            if circuit is not None:
                return validate_state(result, circuit)
        elif name == "run_batch":
            circuits = args[0] if len(args) > 0 else kwargs.get("circuits")
            if circuits is not None:
                return validate_states(result, circuits)
        elif name == "run_density":
            circuit = args[0] if len(args) > 0 else kwargs.get("circuit")
            if circuit is not None:
                return validate_density(result, circuit)
        elif name == "sample_batch":
            circuits = args[0] if len(args) > 0 else kwargs.get("circuits")
            shots = args[1] if len(args) > 1 else kwargs.get("shots")
            if circuits is not None:
                if (
                    isinstance(result, (str, bytes, bytearray, Mapping))
                    or not isinstance(result, Sequence)
                    or len(result) != len(circuits)
                ):
                    raise BackendError("Backend returned an invalid sample_batch result sequence.")
                expected_shots = (
                    int(shots)
                    if isinstance(shots, Integral)
                    and not isinstance(shots, bool)
                    and int(shots) > 0
                    else None
                )
                validated = []
                for counts, circuit in zip(result, circuits, strict=True):
                    if not isinstance(counts, Mapping):
                        raise BackendError("Backend sample_batch entries must be mappings.")
                    expected_width = (
                        circuit.num_clbits if circuit.num_clbits > 0 else circuit.num_qubits
                    )
                    total = 0
                    clean_counts = {}
                    for bitstring, count in counts.items():
                        if (
                            not isinstance(bitstring, str)
                            or len(bitstring) != expected_width
                            or any(ch not in ("0", "1") for ch in bitstring)
                        ):
                            raise BackendError(
                                f"Backend returned an invalid measurement bitstring {bitstring!r} "
                                f"(expected length {expected_width} over '0'/'1')."
                            )
                        if (
                            isinstance(count, bool)
                            or not isinstance(count, Integral)
                            or int(count) < 0
                        ):
                            raise BackendError(
                                f"Backend returned an invalid shot count {count!r} "
                                f"for bitstring {bitstring!r}."
                            )
                        c_int = int(count)
                        total += c_int
                        clean_counts[bitstring] = c_int
                    if expected_shots is not None and total != expected_shots:
                        raise BackendError(
                            f"Backend returned {total} total shots, expected {expected_shots}."
                        )
                    validated.append(clean_counts)
                return validated
        return result

    def __getattr__(self, name):
        implementation = getattr(object.__getattribute__(self, "backend"), name)
        if name == "with_shots" and callable(implementation):
            return lambda shots: replace(self, backend=implementation(shots))
        if name in {
            "run",
            "run_density",
            "run_batch",
            "expectations_batch",
            "sample_batch",
            "submit_expectations",
            "submit_samples",
        } and callable(implementation):

            def invoke(*args, **kwargs):
                if not self.is_available():
                    raise BackendUnavailableError(f"QPU {self.name!r} is unavailable.")
                from .recovery import PendingJob

                ticket = self._breaker.acquire()
                try:
                    with recovery_context(self.recovery):
                        result = implementation(*args, **kwargs)
                    if not isinstance(result, PendingJob):
                        result = self._validate_sync_result(name, result, args, kwargs)
                except BaseException as exc:
                    if (
                        getattr(exc, "submitted", None) is not False
                        and isinstance(exc, Exception)
                        and (
                            self.recovery.transient(exc)
                            or (
                                isinstance(exc, BackendError)
                                and not isinstance(exc, BackendUnavailableError)
                            )
                        )
                    ):
                        self._breaker.failure(ticket)
                    else:
                        self._breaker.abandon_probe(ticket)
                    raise
                if isinstance(result, PendingJob):
                    result._track_breaker(self._breaker, ticket)
                else:
                    self._breaker.success(ticket)
                return result

            return invoke
        return implementation


def register_qpu_backend(
    backend, *, available=_UNSET, replace=False, profile=_UNSET, recovery=None
):
    """Register configured hardware; auto requires a fresh cost/quality quote."""
    from .backends import register_backend

    if (
        profile is not _UNSET
        and profile is not None
        and not isinstance(profile, ExecutionProfile)
        and not callable(profile)
    ):
        raise ValidationError("profile must be ExecutionProfile or a read-only quote callback.")
    if isinstance(backend, QPUBackend):
        from dataclasses import replace as amend

        wrapped = amend(
            backend,
            available=backend.available if available is _UNSET else available,
            execution_profile=backend.execution_profile if profile is _UNSET else profile,
            recovery=backend.recovery if recovery is None else recovery,
            _breaker=backend._breaker if recovery is None else None,
        )
    else:
        wrapped = QPUBackend(
            backend,
            True if available is _UNSET else available,
            None if profile is _UNSET else profile,
            RecoveryPolicy() if recovery is None else recovery,
        )
    register_backend(wrapped, replace=replace)
    return wrapped


class _GPUFallbackBackend:
    """Wrap an auto-resolved GPU backend so runtime GPU OOM degrades cleanly to CPU."""

    def __init__(self, backend, scheduler, task, circuits, observables, options, shots):
        self.backend = backend
        self._scheduler = scheduler
        self._task = task
        self._circuits = circuits
        self._observables = observables
        self._options = options
        self._shots = shots

    def __getattr__(self, name):
        target = getattr(self.backend, name)
        if name in {
            "expectations_batch",
            "sample_batch",
            "run",
            "run_density",
            "run_batch",
        } and callable(target):

            def invoke_with_fallback(*args, **kwargs):
                try:
                    return target(*args, **kwargs)
                except Exception as exc:
                    call_options = kwargs.get("options", self._options)
                    fallback = self._scheduler._gpu_cpu_fallback(
                        self.backend,
                        exc,
                        self._task,
                        self._circuits,
                        self._observables,
                        options=call_options,
                        shots=self._shots,
                    )
                    if fallback is None:
                        raise
                    impl = getattr(fallback, name, None)
                    if not callable(impl):
                        raise
                    return impl(*args, **kwargs)

            return invoke_with_fallback
        return target


def resolve_backend(backend, task, circuits, observables=(), *, options, shots=None, workload=None):
    """Resolve only automatic routing; explicit backend instances remain pinned."""
    if not isinstance(backend, PriorityBackend):
        return backend
    selected = backend.plan(
        circuits,
        task=task,
        observables=observables,
        options=options,
        shots=shots,
        workload=workload,
    )._backend
    if selected.capabilities.device_type == "GPU":
        return _GPUFallbackBackend(selected, backend, task, circuits, observables, options, shots)
    return selected


@dataclass(frozen=True)
class PriorityBackend:
    name: str = "auto"
    require_exact: bool = False
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_expectations=True,
            native_sampling=True,
            density_matrix=True,
            channels=True,
            reset=True,
            classical_control=True,
            runtime_index_checks=True,
            mid_circuit_measurements=True,
            measurement_expectations=True,
        )
    )

    def __post_init__(self):
        if type(self.require_exact) is not bool:
            raise ValidationError("require_exact must be a boolean.")

    def plan(
        self,
        circuits,
        *,
        task="expectations",
        observables=(),
        options=None,
        shots=None,
        workload=None,
        native_candidates=(),
        allowed_devices=None,
        _collect=False,
    ):
        """Inspect an automatic route without executing a circuit or cloud job."""
        from ..ir.compiler import decompose
        from ..ir.core import Circuit
        from ..ir.observables import SparseHamiltonian, SparsePauliString
        from .backends import _LOCK, _REGISTRY, check_effects, get_backend

        methods = {
            "expectations": "expectations_batch",
            "sampling": "sample_batch",
            "statevector": "run",
            "density": "run_density",
        }
        if task not in methods:
            raise ValidationError("Unknown dispatch task.")
        if shots is not None:
            validate_shots(shots)
        if allowed_devices is not None:
            allowed_devices = frozenset(_as_tuple(allowed_devices, "allowed_devices"))
            if not allowed_devices or allowed_devices - {"QPU", "GPU", "CPU"}:
                raise ValidationError("allowed_devices must contain QPU, GPU or CPU.")
        circuits = (circuits,) if isinstance(circuits, Circuit) else _as_tuple(circuits, "circuits")
        if not circuits:
            raise ValidationError("Dispatch planning requires at least one circuit.")
        if any(not isinstance(c, Circuit) for c in circuits):
            raise ValidationError("Dispatch inputs must be Circuit objects.")
        observables = _dispatch_readouts(observables, circuits, task)
        sparse = task == "expectations" and any(
            isinstance(obs, (SparsePauliString, SparseHamiltonian)) for obs in observables
        )
        options = ExecutionOptions() if options is None else options
        if not isinstance(options, ExecutionOptions):
            raise ValidationError("options must be ExecutionOptions.")
        if any(
            options.max_qubits is not None and c.num_qubits > options.max_qubits for c in circuits
        ):
            raise ResourceError("Circuit exceeds the requested qubit limit.")
        with _LOCK:
            devices = [d for d in _REGISTRY.values() if d.capabilities.device_type == "QPU"]
            configured_gpu = tuple(
                sorted(
                    (d for d in _REGISTRY.values() if d.capabilities.device_type == "GPU"),
                    key=lambda d: d.name,
                )
            )
            names = set(_REGISTRY) | {"gpu", "cpu"}
        native_candidates = _as_tuple(native_candidates, "native_candidates")
        for device in native_candidates:
            if (
                not isinstance(getattr(device, "name", None), str)
                or not device.name
                or device.name in names
                or not isinstance(getattr(device, "capabilities", None), BackendCapabilities)
                or getattr(getattr(device, "capabilities", None), "device_type", None)
                not in {"GPU", "CPU"}
            ):
                raise ValidationError(
                    "Native candidates need unique local backend names and capabilities."
                )
            names.add(device.name)
        candidates, eligible = [], []
        # Lazy resolution keeps Torch and cloud SDKs outside a core-only import.
        native_gpu = tuple(d for d in native_candidates if d.capabilities.device_type == "GPU")
        native_cpu = tuple(d for d in native_candidates if d.capabilities.device_type == "CPU")
        # A framework-native candidate replaces the generic implementation for
        # its platform, so its quote is applied to the engine actually used.
        gpu_defaults = configured_gpu + (
            () if any(d.name == "gpu" for d in configured_gpu) else ("gpu",)
        )
        for device in (*devices, *(native_gpu or gpu_defaults), *(native_cpu or ("cpu",))):
            if isinstance(device, str):
                device = get_backend(device)
            try:
                caps = device.capabilities
                if allowed_devices is not None and caps.device_type not in allowed_devices:
                    raise ResourceError("Device is outside the required execution contract.")
                available = _preflight(device, getattr(device, "is_available", lambda: True))
                if type(available) is not bool:
                    raise ValidationError("Device availability must be a boolean.")
                if not available:
                    raise ResourceError("Device is unavailable or has not been enabled.")
                if not callable(getattr(device, methods[task], None)):
                    raise ValidationError(f"No {task} interface.")
                if task == "expectations" and not caps.native_expectations:
                    raise ValidationError("No native expectation interface.")
                if sparse and not caps.sparse_observables:
                    raise ValidationError("Backend requires dense observables.")
                if task == "sampling" and not caps.native_sampling:
                    raise ValidationError("No native sampling interface.")
                if (
                    task == "sampling"
                    and caps.device_type != "CPU"
                    and any(
                        c.num_clbits > memory_budget(options.max_memory_mb) * 2**20
                        for c in circuits
                    )
                ):
                    raise ResourceError(
                        "The native sampler's full classical strings exceed the budget."
                    )
                if task == "density" and not caps.density_matrix:
                    raise ValidationError("No density matrix interface.")
                if task == "expectations" and self.require_exact and not caps.exact_expectations:
                    raise ValidationError("Exact expectations are required by this policy.")
                for circuit in circuits:
                    if caps.max_qubits is not None and circuit.num_qubits > caps.max_qubits:
                        raise ResourceError("Circuit exceeds the device's physical width.")
                    check_effects(circuit, device, expectation=task == "expectations")
                    if task == "statevector" and circuit.has_effects:
                        raise ValidationError("Effects do not have a single pure output state.")
                    decompose(circuit, basis=caps.gates)
                admit = getattr(device, "admit", None)
                if admit is not None:
                    _preflight(device, partial(admit, task, circuits, observables, options=options))
            except (
                MissingDependencyError,
                ResourceError,
                ConversionError,
                ValidationError,
                BackendUnavailableError,
            ) as exc:
                candidates.append(
                    DispatchCandidate(device.name, device.capabilities.device_type, False, str(exc))
                )
                continue
            candidates.append(
                DispatchCandidate(
                    device.name,
                    device.capabilities.device_type,
                    True,
                    "Available and supports the requested task and resource policy.",
                )
            )
            eligible.append(device)
            if _collect:
                continue
            return DispatchPlan(
                device.name, device.capabilities.device_type, task, tuple(candidates), device
            )
        if _collect:
            return tuple(eligible), tuple(candidates)
        raise ResourceError(
            "No eligible device. " + "; ".join(f"{c.backend}: {c.reason}" for c in candidates)
        )

    def _gpu_cpu_fallback(
        self, device, exc, task, circuits, observables=(), *, options, shots=None
    ):
        if device.capabilities.device_type != "GPU" or not _is_gpu_degradation_error(exc):
            return None
        _release_gpu_memory()
        try:
            return self.plan(
                circuits,
                task=task,
                observables=observables,
                options=options,
                shots=shots,
                allowed_devices={"CPU"},
            )._backend
        except Exception:
            return None

    def expectations_batch(self, circuits, observables, *, options):
        from ..sim.batch import expectations_batch

        device = resolve_backend(self, "expectations", circuits, observables, options=options)
        try:
            return expectations_batch(circuits, observables, backend=device, **options.__dict__)
        except Exception as exc:
            fallback = self._gpu_cpu_fallback(
                device, exc, "expectations", circuits, observables, options=options
            )
            if fallback is None:
                raise
            return expectations_batch(circuits, observables, backend=fallback, **options.__dict__)

    def sample_batch(self, circuits, shots, *, options):
        from ..sim.batch import execute_batch

        device = resolve_backend(self, "sampling", circuits, options=options, shots=shots)
        try:
            return [
                r.counts
                for r in execute_batch(circuits, shots=shots, backend=device, **options.__dict__)
            ]
        except Exception as exc:
            fallback = self._gpu_cpu_fallback(
                device, exc, "sampling", circuits, options=options, shots=shots
            )
            if fallback is None:
                raise
            return [
                r.counts
                for r in execute_batch(circuits, shots=shots, backend=fallback, **options.__dict__)
            ]

    def run(self, circuit, *, options):
        from ._validation import invoke

        device = resolve_backend(self, "statevector", [circuit], options=options)
        try:
            return invoke(device, "run", circuit, options=options)
        except Exception as exc:
            fallback = self._gpu_cpu_fallback(
                device, exc, "statevector", [circuit], options=options
            )
            if fallback is None:
                raise
            return invoke(fallback, "run", circuit, options=options)

    def run_density(self, circuit, *, options):
        from ._validation import invoke

        device = resolve_backend(self, "density", [circuit], options=options)
        try:
            return invoke(device, "run_density", circuit, options=options)
        except Exception as exc:
            fallback = self._gpu_cpu_fallback(device, exc, "density", [circuit], options=options)
            if fallback is None:
                raise
            return invoke(fallback, "run_density", circuit, options=options)


def _feedback_key(device, request, shots, *, rows=None):
    # Shape/resource class, not parameter values or user data. Profile sources
    # distinguish layouts and calibration regimes chosen by a quote callback.
    width = max(c.num_qubits for c in request.circuits)
    digest = hashlib.sha256()
    topologies = set()
    for circuit in request.circuits:
        topology = hashlib.sha256()
        for path, op in circuit.walk_operations():
            topology.update(
                repr((path, op.name, op.qubits, op.clbits, len(op.params), op.condition)).encode()
            )
        topologies.add(topology.digest())
    for topology in sorted(topologies):
        digest.update(topology)
    digest.update(repr(request.observables).encode())
    if rows is None:
        rows = max(len(request.circuits), request.workload.batch_size or 0)
    return device.name, request.task, width, digest.hexdigest(), rows.bit_length(), shots


@dataclass(frozen=True)
class CostAwareBackend(PriorityBackend):
    """Rank feasible quotes, with QPU/GPU/CPU order only breaking equal scores.

    Missing QPU prices/noise/queue estimates never imply free or fast hardware.
    Without quotes, unconstrained local execution remains available and is
    explicitly labelled unprofiled. PriorityBackend retains the legacy policy.
    """

    policy: SchedulingPolicy = field(default_factory=SchedulingPolicy)
    workload: TrainingWorkload = field(default_factory=TrainingWorkload)
    profiles: object = field(default_factory=dict, repr=False, compare=False)
    feedback: object = field(default_factory=ExecutionFeedback, repr=False, compare=False)
    ledger: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.policy, SchedulingPolicy) or not isinstance(
            self.workload, TrainingWorkload
        ):
            raise ValidationError("Expected SchedulingPolicy and TrainingWorkload.")
        try:
            profiles = dict(self.profiles)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "profiles must map backend names to profiles or callbacks."
            ) from exc
        if any(
            not isinstance(k, str) or (not isinstance(v, ExecutionProfile) and not callable(v))
            for k, v in profiles.items()
        ):
            raise ValidationError("profiles must map backend names to profiles or callbacks.")
        if not isinstance(self.feedback, ExecutionFeedback):
            raise ValidationError("feedback must be ExecutionFeedback.")
        if self.ledger is not None and not isinstance(self.ledger, BudgetLedger):
            raise ValidationError("ledger must be BudgetLedger or None.")
        object.__setattr__(self, "profiles", MappingProxyType(profiles))

    def __getstate__(self):
        return {**self.__dict__, "profiles": dict(self.profiles)}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__post_init__()

    def _quote(self, device, request):
        profile = self.profiles.get(device.name, getattr(device, "execution_profile", None))
        if callable(profile):
            profile = _preflight(device, lambda: profile(request))
        if profile is None:
            raise ResourceError("No workload cost/quality profile; QPU capability is not a quote.")
        if not isinstance(profile, ExecutionProfile):
            raise ValidationError("Quote callbacks must return ExecutionProfile.")
        if device.capabilities.device_type == "QPU" and any(
            getattr(profile, name) is None
            for name in ("queue_seconds", "cost_per_second", "noise_bias")
        ):
            raise ResourceError("QPU quotes require explicit queue, pricing and noise estimates.")
        if self.ledger is not None and profile.cost_per_second is None:
            raise ResourceError("Spending admission requires explicit pricing.")
        exact = request.task in {"statevector", "density"} or (
            request.task == "expectations" and device.capabilities.exact_expectations
        )
        adjustable = request.task == "expectations" and callable(
            getattr(device, "with_shots", None)
        )
        if device.capabilities.device_type not in request.workload.native_devices:
            request = replace(
                request, workload=replace(request.workload, native_gradient_evaluations=None)
            )
        cost = estimate_cost(
            profile, request, self.policy, exact=exact, adjustable_shots=adjustable
        )
        key = (*_feedback_key(device, request, cost.shots), profile.source)
        median, upper, count = self.feedback.correction(key)
        classical = request.workload.steps * request.workload.classical_seconds_per_step
        margin = 1 + self.policy.risk_sigma * profile.relative_uncertainty
        corrected = replace(
            cost,
            seconds=max(0, cost.seconds - classical) * median + classical,
            upper_seconds=max(0, cost.upper_seconds - classical * margin) * upper
            + classical * margin,
            observations=count,
        )
        if request.workload.execution_batches is not None:
            corrected = self._phase_feedback(device, profile, request, cost, exact)
        check_cost(corrected, self.policy)
        if (
            self.ledger is not None
            and self.ledger.reserved + corrected.upper_cost > self.ledger.limit
        ):
            raise ResourceError("Forecast exceeds the remaining session spending budget.")
        return profile, corrected, key, cost

    def _phase_feedback(self, device, profile, request, cost, exact):
        """Correct known sequential call phases using their own observed batch classes."""
        seconds = request.workload.steps * request.workload.classical_seconds_per_step
        uncertainty = 1 + self.policy.risk_sigma * profile.relative_uncertainty
        upper = seconds * uncertainty
        observations = {}
        for rows, repeats, (wall, *_) in _execution_phases(profile, request, exact, cost.shots):
            key = (*_feedback_key(device, request, cost.shots, rows=rows), profile.source)
            median, margin, count = self.feedback.correction(key)
            observations[key] = count
            seconds += repeats * wall * median
            upper += repeats * wall * uncertainty * margin
        return replace(
            cost, seconds=seconds, upper_seconds=upper, observations=sum(observations.values())
        )

    def native_plan(self, circuit, bindings, batch_shape, *, task, options):
        import math

        import numpy as np

        try:
            shape = np.broadcast_shapes(
                *(np.shape(v) for v in (bindings or {}).values()),
                () if batch_shape is None else tuple(batch_shape),
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError("Native binding shapes cannot be broadcast together.") from exc
        count = max(1, math.prod(shape))
        if count * 8 * (1 + len(bindings or {})) > memory_budget(options.max_memory_mb) * 2**20:
            raise ResourceError("Native batch metadata exceeds the memory budget.")
        previous = self.workload
        batch_size = max(previous.batch_size or sum(previous.execution_batches or ()), count)
        batches = previous.execution_batches
        if batches is not None and sum(batches) != batch_size:
            batches = None
        work = replace(previous, batch_size=batch_size, execution_batches=batches)
        return self.plan([circuit], task=task, options=options, workload=work), count

    def plan(
        self,
        circuits,
        *,
        task="expectations",
        observables=(),
        options=None,
        shots=None,
        workload=None,
        only_backend=None,
        native_candidates=(),
        allowed_devices=None,
        _alternatives=False,
    ):
        from ..ir.core import Circuit

        circuits = (circuits,) if isinstance(circuits, Circuit) else _as_tuple(circuits, "circuits")
        if not circuits:
            raise ValidationError("Dispatch planning requires at least one circuit.")
        if any(not isinstance(c, Circuit) for c in circuits):
            raise ValidationError("Dispatch inputs must be Circuit objects.")
        observables = _dispatch_readouts(observables, circuits, task)
        if shots is not None:
            shots = validate_shots(shots)
        work = self.workload if workload is None else workload
        if not isinstance(work, TrainingWorkload):
            raise ValidationError("workload must be TrainingWorkload.")
        options = ExecutionOptions() if options is None else options
        devices, admission = super().plan(
            circuits,
            task=task,
            observables=observables,
            options=options,
            native_candidates=native_candidates,
            allowed_devices=allowed_devices,
            _collect=True,
        )
        if only_backend is not None:
            if not isinstance(only_backend, str):
                raise ValidationError("only_backend must be a backend name.")
            devices = tuple(d for d in devices if d.name == only_backend)
        request = SchedulingRequest(circuits, observables, task, options, work, shots)
        candidates = list(admission)
        by_name = {c.backend: i for i, c in enumerate(candidates)}
        quoted, costs, unprofiled = [], [], []
        constrained = (
            self.policy.require_profiles
            or self.ledger is not None
            or any(
                getattr(self.policy, k) is not None for k in ("max_cost", "max_seconds", "max_rmse")
            )
        )
        for device in devices:
            try:
                profile, cost, key, _ = self._quote(device, request)
            except (ResourceError, BackendUnavailableError, ValidationError) as exc:
                missing = (
                    device.name not in self.profiles
                    and getattr(device, "execution_profile", None) is None
                )
                fallback = missing and device.capabilities.device_type != "QPU" and not constrained
                if fallback:
                    unprofiled.append(device)
                candidates[by_name[device.name]] = DispatchCandidate(
                    device.name, device.capabilities.device_type, fallback, str(exc)
                )
                continue
            candidates[by_name[device.name]] = DispatchCandidate(
                device.name,
                device.capabilities.device_type,
                True,
                "Feasible workload forecast using the configured execution profiles.",
                cost.to_dict(),
            )
            quoted.append((device, profile, key))
            costs.append(cost)
        if costs:
            selected, frontier = select_cost(costs, self.policy)

            def materialize(index):
                device, profile, _ = quoted[index]
                if (
                    task == "expectations"
                    and costs[index].shots
                    and not device.capabilities.exact_expectations
                    and callable(getattr(device, "with_shots", None))
                ):
                    device = device.with_shots(costs[index].shots)
                observed = _ObservedBackend(
                    device, self, profile, task, observables, costs[index].shots
                )
                return DispatchPlan(
                    device.name,
                    device.capabilities.device_type,
                    task,
                    tuple(candidates),
                    observed,
                    "pareto_cost_quality_forecast",
                    tuple(quoted[i][0].name for i in frontier),
                )

            if _alternatives:
                return tuple(
                    materialize(i) for i in (selected, *(j for j in frontier if j != selected))
                )
            return materialize(selected)
        if unprofiled:
            device = unprofiled[0]
            plan = DispatchPlan(
                device.name,
                device.capabilities.device_type,
                task,
                tuple(candidates),
                device,
                "unprofiled_local_fallback",
            )
            return (plan,) if _alternatives else plan
        raise ResourceError(
            "No cost/quality-feasible device. "
            + "; ".join(f"{c.backend}: {c.reason}" for c in candidates)
        )

    def alternatives(self, circuits, **options):
        """Return nondominated execution views from one admission/quote snapshot."""
        return self.plan(circuits, _alternatives=True, **options)


class _ObservedBackend:
    def __init__(self, backend, scheduler, profile, task, observables, shots):
        self.backend, self.scheduler, self.profile = backend, scheduler, profile
        self.task, self.observables, self.shots = task, observables, shots

    def __getattr__(self, name):
        if name in {"name", "capabilities", "is_available", "device", "precision"}:
            return getattr(self.backend, name)
        if name in {"submit_expectations", "submit_samples", "run_batch"} and callable(
            getattr(self.backend, name, None)
        ):
            return getattr(self, f"_{name}")
        raise AttributeError(name)

    def _submit_expectations(self, circuits, observables, *, options=None):
        return self._batch_call("submit_expectations", circuits, observables, options=options)

    def _submit_samples(self, circuits, shots, *, options=None):
        return self._batch_call("submit_samples", circuits, shots, options=options)

    def _run_batch(self, circuits, *, options=None):
        return self._batch_call("run_batch", circuits, options=options)

    def _batch_call(self, method, circuits, *args, options=None):
        from ..errors import _as_tuple
        from ..ir.core import Circuit
        from ..sim.batch import _limits, _observables
        from .backends import check_effects

        circuits = (circuits,) if isinstance(circuits, Circuit) else _as_tuple(circuits, "circuits")
        options = ExecutionOptions() if options is None else options
        if not isinstance(options, ExecutionOptions):
            raise ValidationError("options must be ExecutionOptions.")
        if not circuits or any(not isinstance(circuit, Circuit) for circuit in circuits):
            raise ValidationError("Submit at least one Circuit.")
        _limits(circuits, self.backend, options.max_qubits)
        for circuit in circuits:
            if circuit.parameters:
                raise ValidationError("Submission requires fully bound circuits.")
            if method == "run_batch" and circuit.has_effects:
                raise ValidationError("Statevector batches require unitary circuits.")
            check_effects(circuit, self.backend, expectation=method == "submit_expectations")
        if method == "submit_expectations":
            args = (
                _observables(args[0], circuits, allow_sparse=self.capabilities.sparse_observables),
            )
        elif method == "submit_samples":
            args = (validate_shots(args[0]),)
        return self._invoke(method, circuits, circuits, *args, options=options)

    @compute_operation
    def _invoke(self, method, circuits, *args, options, callback=None, retry=False):
        from .recovery import PendingJob

        task = {
            "expectations_batch": "expectations",
            "submit_expectations": "expectations",
            "sample_batch": "sampling",
            "submit_samples": "sampling",
            "run": "statevector",
            "run_batch": "statevector",
            "run_density": "density",
        }.get(method, self.task)
        observables = tuple(args[1]) if task == "expectations" and method else self.observables
        shots = args[1] if method in {"sample_batch", "submit_samples"} else (self.shots or None)
        if method in {"expectations_batch", "submit_expectations"}:
            from ..ir.observables import _pauli_terms

            terms = (term for observable in observables for term in _pauli_terms(observable))
            if not any(term.coefficient for term in terms):
                from concurrent.futures import Future

                import numpy as np

                shape = len(circuits), len(observables)
                get_compute_kernel().admit(shape[0] * shape[1], options.max_memory_mb, itemsize=8)
                values = np.zeros(shape)
                if method == "expectations_batch":
                    return values
                job = Future()
                job.set_result(values)
                return PendingJob(job, lambda result, _: result, backend=self.name, metadata={})
        request = SchedulingRequest(
            circuits,
            observables,
            task,
            options,
            TrainingWorkload(),
            shots,
        )
        # Refresh queue/calibration quotes at each actual submission, including
        # a ShiftPlan pinned for training. Never migrate its noise model mid-VJP.
        ledger = self.scheduler.ledger
        available = getattr(self.backend, "is_available", None)
        if callable(available) and not _preflight(self.backend, available):
            raise BackendUnavailableError(f"Backend {self.backend.name!r} is unavailable.")
        try:
            profile, cost, key, raw = self.scheduler._quote(self.backend, request)
        except ResourceError as exc:
            if retry:
                raise BackendUnavailableError(str(exc)) from exc
            raise
        if (
            method in {"submit_expectations", "submit_samples"}
            and len(circuits) > profile.max_batch_size
        ):
            raise ResourceError("Asynchronous submission exceeds the quoted provider batch size.")
        if ledger is not None:
            try:
                ledger.reserve(cost.upper_cost)
            except ResourceError as exc:
                if retry:
                    raise BackendUnavailableError(str(exc)) from exc
                raise
        start = time.perf_counter()
        if (
            method in {"expectations_batch", "sample_batch", "run_batch"}
            and len(circuits) > profile.max_batch_size
        ):
            result = self._dispatch_batches(method, args, circuits, profile, options, cost)
        else:
            try:
                call = callback or partial(getattr(self.backend, method), *args, options=options)
            except BaseException:
                if ledger is not None:
                    ledger._release_unsubmitted(cost.upper_cost)
                raise
            result = self._submit(call, profile, cost.upper_cost)
        if not isinstance(result, PendingJob):
            self.scheduler.feedback.observe(key, raw.seconds, time.perf_counter() - start)
        return result

    def _submit(self, call, profile, charge):
        ledger = self.scheduler.ledger
        try:
            try:
                profile.check_fresh()
            except ResourceError as exc:
                raise BackendUnavailableError(str(exc)) from exc
            return call()
        except BaseException as exc:
            unsubmitted = isinstance(exc, (ValidationError, ResourceError, ConversionError)) or (
                self.backend.capabilities.device_type == "GPU"
                and isinstance(exc, Exception)
                and _is_gpu_degradation_error(exc)
            )
            default = False if unsubmitted else None
            if ledger is not None and getattr(exc, "submitted", default) is False:
                ledger._release_unsubmitted(charge)
            raise

    def _dispatch_batches(self, method, args, circuits, profile, options, cost):
        import numpy as np

        from ..sim._cuda import CUDABackend

        ledger = self.scheduler.ledger
        try:
            chunks = [
                circuits[i : i + profile.max_batch_size]
                for i in range(0, len(circuits), profile.max_batch_size)
            ]
            seeds = (
                [None] * len(chunks)
                if options.seed is None
                else [
                    int(seed.generate_state(1)[0])
                    for seed in np.random.SeedSequence(options.seed).spawn(len(chunks))
                ]
            )
            locals_ = [replace(options, seed=seed) for seed in seeds]
            gpu = None
            if isinstance(self.backend, CUDABackend):
                import torch

                selected = torch.device(self.backend.device or "cuda")
                gpu = torch.cuda.current_device() if selected.index is None else selected.index
            implementation = getattr(self.backend, method)
            # Billing consists of one job fee per chunk plus a per-row charge.
            job = profile.cost_per_job * (
                1 + self.scheduler.policy.risk_sigma * profile.relative_uncertainty
            )
            variable = max(0, cost.upper_cost - len(chunks) * job)
            charges = [job + variable * (len(chunk) / len(circuits)) for chunk in chunks[:-1]]
            charges.append(max(0, cost.upper_cost - sum(charges)))
        except BaseException:
            if ledger is not None:
                ledger._release_unsubmitted(cost.upper_cost)
            raise

        def execute(index):
            with nullcontext() if gpu is None else torch.cuda.device(gpu):
                return implementation(chunks[index], *args[1:], options=locals_[index])

        entered = set()

        def submit(index):
            entered.add(index)
            return self._submit(partial(execute, index), profile, charges[index])

        def resume(index):
            chunk = chunks[index]
            return self._invoke(method, chunk, chunk, *args[1:], options=locals_[index], retry=True)

        def combine(results):
            return (
                np.concatenate(results, axis=0)
                if method == "expectations_batch"
                else [row for chunk in results for row in chunk]
            )

        indices = range(len(chunks))
        calls = [partial(copy_context().run, submit, i) for i in indices]
        pending = PendingBatch([partial(copy_context().run, resume, i) for i in indices], combine)
        try:
            if profile.concurrency == 1:
                for i, call in enumerate(calls):
                    pending.take(i, call)
            else:
                with ThreadPoolExecutor(max_workers=min(profile.concurrency, len(chunks))) as pool:
                    futures = [pool.submit(pending.take, i, call) for i, call in enumerate(calls)]
                    for future in futures:
                        future.result()
        except BaseException:
            if ledger is not None:
                unentered = sum(charges[i] for i in indices if i not in entered)
                if unentered > 0:
                    ledger._release_unsubmitted(unentered)
            raise
        return pending.assemble()

    def expectations_batch(self, circuits, observables, *, options):
        from ..sim.batch import _observables

        circuits = _as_tuple(circuits, "circuits")
        observables = _observables(
            observables, circuits, allow_sparse=self.capabilities.sparse_observables
        )
        return self._invoke("expectations_batch", circuits, circuits, observables, options=options)

    def sample_batch(self, circuits, shots, *, options):
        shots, circuits = validate_shots(shots), _as_tuple(circuits, "circuits")
        return self._invoke("sample_batch", circuits, circuits, shots, options=options)

    def run(self, circuit, *, options):
        return self._invoke("run", (circuit,), circuit, options=options)

    def run_density(self, circuit, *, options):
        return self._invoke("run_density", (circuit,), circuit, options=options)

    def run_native(self, callback, circuit, rows, *, options):
        return self._invoke(None, (circuit,) * rows, options=options, callback=callback)


def configure_runtime(*, policy=None, workload=None, profiles=None, ledger=None):
    """Install the process-local automatic policy; no credentials/jobs are accessed."""
    from .backends import _LOCK, _REGISTRY

    backend = CostAwareBackend(
        policy=SchedulingPolicy() if policy is None else policy,
        workload=TrainingWorkload() if workload is None else workload,
        profiles={} if profiles is None else profiles,
        ledger=ledger,
    )
    with _LOCK:
        _REGISTRY["auto"] = backend
    return backend


@contextmanager
def runtime_context(*, backend=None, policy=None, workload=None, profiles=None, ledger=None):
    """Select a scheduler in one thread or async task without changing the registry."""
    if backend is not None and any(v is not None for v in (policy, workload, profiles, ledger)):
        raise ValidationError("Select an explicit backend or scheduler options.")
    from .backends import get_backend

    selected = (
        get_backend(backend)
        if backend is not None
        else CostAwareBackend(
            policy=SchedulingPolicy() if policy is None else policy,
            workload=TrainingWorkload() if workload is None else workload,
            profiles={} if profiles is None else profiles,
            ledger=ledger,
        )
    )
    token = _RUNTIME_CONTEXT.set(selected)
    try:
        yield selected
    finally:
        _RUNTIME_CONTEXT.reset(token)
