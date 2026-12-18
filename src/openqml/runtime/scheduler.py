"""Capability admission and cost-aware dispatch before submitting work."""

import hashlib
import logging
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from numbers import Integral
from threading import Lock
from types import MappingProxyType
from typing import Any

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

_TASK_TO_METHOD = MappingProxyType(
    {
        "expectations": "expectations_batch",
        "sampling": "sample_batch",
        "statevector": "run",
        "density": "run_density",
    }
)
_METHOD_TO_TASK = MappingProxyType(
    {
        "expectations_batch": "expectations",
        "submit_expectations": "expectations",
        "sample_batch": "sampling",
        "submit_samples": "sampling",
        "run": "statevector",
        "run_batch": "statevector",
        "run_density": "density",
    }
)
_QPU_TRACKED_METHODS = frozenset(
    {
        "run",
        "run_density",
        "run_batch",
        "expectations_batch",
        "sample_batch",
        "submit_expectations",
        "submit_samples",
    }
)
_GPU_FALLBACK_METHODS = frozenset(
    {
        "expectations_batch",
        "sample_batch",
        "run",
        "run_density",
        "run_batch",
    }
)
_OBSERVED_PASSTHROUGH_ATTRS = frozenset(
    {"name", "capabilities", "is_available", "device", "precision"}
)
_OBSERVED_BATCH_METHODS = frozenset({"submit_expectations", "submit_samples", "run_batch"})
_ALLOWED_DEVICE_TYPES = frozenset({"QPU", "GPU", "CPU"})
_NATIVE_DEVICE_TYPES = frozenset({"GPU", "CPU"})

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

_STATIC_DECOMP_RULES = {
    "id": (),
    "u": ("p", "ry", "p"),
    "h": ("u",),
    "x": ("u",),
    "y": ("u",),
    "s": ("p",),
    "sdg": ("p",),
    "t": ("p",),
    "tdg": ("p",),
    "z": ("p",),
    "sx": ("h", "s", "h"),
    "sxdg": ("h", "sdg", "h"),
    "rz": ("p",),
    "p": ("rz",),
    "rx": ("p", "ry", "p"),
    "ry": ("p", "rx", "p"),
    "swap": ("cx", "cx", "cx"),
    "cx": ("h", "cz", "h"),
    "cy": ("sdg", "cx", "s"),
    "cz": ("h", "cx", "h"),
    "ccx": (
        "h",
        "cx",
        "tdg",
        "cx",
        "t",
        "cx",
        "tdg",
        "cx",
        "t",
        "t",
        "h",
        "cx",
        "t",
        "tdg",
        "cx",
    ),
    "rzz": ("cx", "rz", "cx"),
    "rxx": ("h", "h", "cx", "rz", "cx", "h", "h"),
    "ryy": ("sdg", "sdg", "h", "h", "cx", "rz", "cx", "h", "h", "s", "s"),
    "cry": ("ry", "cx", "ry", "cx"),
    "crz": ("rz", "cx", "rz", "cx"),
    "crx": ("h", "crz", "h"),
    "cp": ("p", "p", "cx", "p", "cx"),
    "ch": ("cz", "cry"),
    "cswap": ("cx", "ccx", "cx"),
    "iswap": ("swap", "s", "s", "cz"),
}
_U_SHORTCUT_GATES = frozenset({"rx", "ry", "rz", "p"})
_MAX_DECOMP_OPS = 100_000
_MAX_DECOMP_DEPTH = 64
_MAX_SUMMARY_CACHE = 4096

_CIRCUIT_SUMMARY_CACHE: dict[int, tuple[weakref.ref, "_CircuitSummary"]] = {}
_SUMMARY_LOCK = Lock()


class _CircuitSummary:
    """Cached structural metadata for a Circuit instance."""

    __slots__ = (
        "has_effects",
        "has_blocks",
        "max_depth",
        "total_ops",
        "non_unitary_count",
        "unitary_counts",
        "topology_digest",
    )

    def __init__(
        self,
        has_effects,
        has_blocks,
        max_depth,
        total_ops,
        non_unitary_count,
        unitary_counts,
    ):
        self.has_effects = has_effects
        self.has_blocks = has_blocks
        self.max_depth = max_depth
        self.total_ops = total_ops
        self.non_unitary_count = non_unitary_count
        self.unitary_counts = unitary_counts
        self.topology_digest = None


def _evict_summary(cid, ref):
    with _SUMMARY_LOCK:
        entry = _CIRCUIT_SUMMARY_CACHE.get(cid)
        if entry is not None and entry[0] is ref:
            _CIRCUIT_SUMMARY_CACHE.pop(cid, None)


def _get_circuit_summary(circuit):
    """Return cached structural metadata for a circuit without hashing its operations."""
    cid = id(circuit)
    entry = _CIRCUIT_SUMMARY_CACHE.get(cid)
    if entry is not None and entry[0]() is circuit:
        return entry[1]

    from ..ir.core import UNITARY_GATES, Circuit

    ops = circuit.operations
    total_ops = len(ops)
    has_effects = False
    has_blocks = False
    max_depth = 0
    non_unitary = 0
    counts: dict[str, int] = {}
    pending = None

    for op in ops:
        name = op.name
        if name in UNITARY_GATES:
            key = (
                ("unitary:1" if len(op.qubits) == 1 else "unitary:multi")
                if name == "unitary"
                else name
            )
            counts[key] = counts.get(key, 0) + 1
        else:
            non_unitary += 1
            if name != "barrier":
                has_effects = True
        if op.blocks:
            has_blocks = True
            if pending is None:
                pending = []
            for block in op.blocks:
                pending.append((block, 1))

    if pending is not None:
        height_memo = {}

        def _dag_height(node):
            nid = id(node)
            cached_h = height_memo.get(nid)
            if cached_h is not None:
                return cached_h
            best = 0
            for child_op in node.operations:
                if child_op.blocks:
                    for sub in child_op.blocks:
                        h = 1 + _dag_height(sub)
                        if h > best:
                            best = h
            height_memo[nid] = best
            return best

        max_depth = _dag_height(circuit)
        block_memo: dict[int, tuple[int, int, dict[str, int]]] = {}
        active_blocks: set[int] = {cid}

        def _block_stats(body: Circuit) -> tuple[int, int, dict[str, int]]:
            bid = id(body)
            cached = block_memo.get(bid)
            if cached is not None:
                return cached
            if bid in active_blocks:
                return 0, 0, {}
            active_blocks.add(bid)
            bops = body.operations
            b_total = len(bops)
            b_non_unitary = 0
            b_counts: dict[str, int] = {}
            for bop in bops:
                bname = bop.name
                if bname in UNITARY_GATES:
                    bkey = (
                        ("unitary:1" if len(bop.qubits) == 1 else "unitary:multi")
                        if bname == "unitary"
                        else bname
                    )
                    b_counts[bkey] = b_counts.get(bkey, 0) + 1
                else:
                    b_non_unitary += 1
                if bop.blocks:
                    for child in bop.blocks:
                        c_total, c_non_u, c_counts = _block_stats(child)
                        b_total += c_total
                        b_non_unitary += c_non_u
                        for ck, cv in c_counts.items():
                            b_counts[ck] = b_counts.get(ck, 0) + cv
            active_blocks.remove(bid)
            res = (b_total, b_non_unitary, b_counts)
            block_memo[bid] = res
            return res

        for body, _depth in pending:
            b_total, b_non_u, b_counts = _block_stats(body)
            total_ops += b_total
            non_unitary += b_non_u
            for bk, bv in b_counts.items():
                counts[bk] = counts.get(bk, 0) + bv

    summary = _CircuitSummary(
        has_effects,
        has_blocks,
        max_depth,
        total_ops,
        non_unitary,
        tuple(counts.items()),
    )

    if type(circuit) is Circuit:
        ref = weakref.ref(circuit, partial(_evict_summary, cid))
        with _SUMMARY_LOCK:
            if len(_CIRCUIT_SUMMARY_CACHE) >= _MAX_SUMMARY_CACHE:
                _CIRCUIT_SUMMARY_CACHE.clear()
            _CIRCUIT_SUMMARY_CACHE[cid] = (ref, summary)
    return summary


@lru_cache(maxsize=256)
def _basis_expansion_table(basis):
    """Precompute exact expanded operation counts for every unitary gate under basis."""
    from ..ir.core import UNITARY_GATES

    has_u = "u" in basis
    has_unitary = "unitary" in basis

    def expand(name, ancestors):
        if name in basis:
            return 1
        if name == "unitary:1":
            return 1 if has_unitary else expand("u", ancestors | {"unitary"})
        if name == "unitary:multi":
            return 1 if has_unitary else None
        if name in ancestors:
            return None
        if has_u and name in _U_SHORTCUT_GATES:
            children = ("u",)
        else:
            children = _STATIC_DECOMP_RULES.get(name)
            if children is None:
                return None
        next_anc = ancestors | {name}
        total = 0
        for child in children:
            sub = expand(child, next_anc)
            if sub is None:
                return None
            total += sub
        return total

    empty = frozenset()
    table = {}
    for gate_name in UNITARY_GATES:
        if gate_name == "unitary":
            table["unitary:1"] = expand("unitary:1", empty)
            table["unitary:multi"] = expand("unitary:multi", empty)
        else:
            table[gate_name] = expand(gate_name, empty)
    return table


def _is_decomposable_fast(summary, basis, full_basis):
    """Return True if circuit is guaranteed to pass decompose(circuit, basis=basis)."""
    if summary.max_depth > _MAX_DECOMP_DEPTH or summary.total_ops > _MAX_DECOMP_OPS:
        return False
    if basis == full_basis:
        return True
    table = _basis_expansion_table(basis)
    expanded = summary.non_unitary_count
    for gate_name, count in summary.unitary_counts:
        factor = table.get(gate_name)
        if factor is None:
            return False
        expanded += factor * count
        if expanded > _MAX_DECOMP_OPS:
            return False
    return True


def _circuit_topology_digest(circuit, summary=None):
    """Return the cached SHA-256 digest of a circuit's gate topology."""
    if summary is None:
        summary = _get_circuit_summary(circuit)
    cached = summary.topology_digest
    if cached is not None:
        return cached
    sha = hashlib.sha256()
    if not summary.has_blocks:
        for idx, op in enumerate(circuit.operations):
            token = (
                f"(({idx},), {op.name!r}, {op.qubits!r}, (), {len(op.params)}, None)"
                if not op.clbits and op.condition is None
                else repr(((idx,), op.name, op.qubits, op.clbits, len(op.params), op.condition))
            )
            sha.update(token.encode())
    else:
        for path, op in circuit.walk_operations():
            sha.update(
                repr((path, op.name, op.qubits, op.clbits, len(op.params), op.condition)).encode()
            )
    digest = sha.digest()
    summary.topology_digest = digest
    return digest


def _request_feedback_signature(request):
    """Compute the device-independent (width, topology_obs_hex) signature once per request."""
    circuits = request.circuits
    if not circuits:
        digest = hashlib.sha256(repr(request.observables).encode()).hexdigest()
        return 0, digest
    seen_ids = set()
    topologies = set()
    width = 0
    for circuit in circuits:
        cid = id(circuit)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        q = circuit.num_qubits
        if q > width:
            width = q
        topologies.add(_circuit_topology_digest(circuit))
    digest = hashlib.sha256()
    if len(topologies) == 1:
        digest.update(next(iter(topologies)))
    else:
        for topology in sorted(topologies):
            digest.update(topology)
    digest.update(repr(request.observables).encode())
    return width, digest.hexdigest()


def _dedupe_circuits(circuits):
    """Deduplicate circuits by object identity while preserving first-seen order."""
    if len(circuits) <= 1:
        return circuits
    seen = set()
    unique = []
    for circuit in circuits:
        cid = id(circuit)
        if cid not in seen:
            seen.add(cid)
            unique.append(circuit)
    return tuple(unique)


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


@dataclass(frozen=True, slots=True)
class DispatchCandidate:
    backend: str
    device: str
    eligible: bool
    reason: str
    estimate: dict | None = None


@dataclass(frozen=True, slots=True)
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
            "candidates": [
                {
                    "backend": c.backend,
                    "device": c.device,
                    "eligible": c.eligible,
                    "reason": c.reason,
                    "estimate": None if c.estimate is None else dict(c.estimate),
                }
                for c in self.candidates
            ],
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
    _cached_caps: object = field(default=None, init=False, repr=False, compare=False)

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
        raw = self.backend.capabilities
        cached = self._cached_caps
        if cached is not None and cached[0] is raw:
            return cached[1]
        resolved = raw if raw.device_type == "QPU" else replace(raw, device_type="QPU")
        object.__setattr__(self, "_cached_caps", (raw, resolved))
        return resolved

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
                        circuit.num_clbits if circuit.has_classical_outputs else circuit.num_qubits
                    )
                    total = 0
                    clean_counts = {}
                    for bitstring, count in counts.items():
                        if (
                            (type(bitstring) is not str and not isinstance(bitstring, str))
                            or len(bitstring) != expected_width
                            or bitstring.strip("01")
                        ):
                            raise BackendError(
                                f"Backend returned an invalid measurement bitstring {bitstring!r} "
                                f"(expected length {expected_width} over '0'/'1')."
                            )
                        if type(count) is int:
                            if count < 0:
                                raise BackendError(
                                    f"Backend returned an invalid shot count {count!r} "
                                    f"for bitstring {bitstring!r}."
                                )
                            c_int = count
                        else:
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
        if name in _QPU_TRACKED_METHODS and callable(implementation):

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

    __slots__ = (
        "backend",
        "_scheduler",
        "_task",
        "_circuits",
        "_observables",
        "_options",
        "_shots",
    )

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
        if name in _GPU_FALLBACK_METHODS and callable(target):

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
        _validated=False,
        _extra_devices=(),
    ):
        """Inspect an automatic route without executing a circuit or cloud job."""
        from ..ir.compiler import decompose
        from ..ir.core import UNITARY_GATES, Circuit
        from ..ir.observables import SparseHamiltonian, SparsePauliString
        from ..sim.adaptive import AdaptiveBackend
        from .backends import _LOCK, _REGISTRY, check_effects, get_backend

        method_name = _TASK_TO_METHOD.get(task)
        if method_name is None:
            raise ValidationError("Unknown dispatch task.")
        if shots is not None:
            validate_shots(shots)
        if allowed_devices is not None:
            allowed_devices = frozenset(_as_tuple(allowed_devices, "allowed_devices"))
            if not allowed_devices or allowed_devices - _ALLOWED_DEVICE_TYPES:
                raise ValidationError("allowed_devices must contain QPU, GPU or CPU.")
        if not _validated:
            circuits = (
                (circuits,) if isinstance(circuits, Circuit) else _as_tuple(circuits, "circuits")
            )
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
        unique_circuits = _dedupe_circuits(circuits)
        max_circuit_qubits = max(c.num_qubits for c in unique_circuits)
        if options.max_qubits is not None and max_circuit_qubits > options.max_qubits:
            raise ResourceError("Circuit exceeds the requested qubit limit.")
        summaries = tuple(_get_circuit_summary(c) for c in unique_circuits)
        any_has_effects = any(s.has_effects for s in summaries)
        max_circuit_clbits = max(c.num_clbits for c in unique_circuits) if task == "sampling" else 0
        clbit_budget = memory_budget(options.max_memory_mb) * 2**20 if task == "sampling" else 0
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
                not in _NATIVE_DEVICE_TYPES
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
        custom_gpu = tuple(d for d in configured_gpu if d.name not in ("cuquantum", "gpu"))
        builtin_gpu_by_name = {d.name: d for d in configured_gpu if d.name in ("cuquantum", "gpu")}
        builtin_gpu: list[Any] = []
        if "cuquantum" in builtin_gpu_by_name:
            builtin_gpu.append(builtin_gpu_by_name["cuquantum"])
        else:
            from importlib.util import find_spec as _find_spec

            if _find_spec("cuquantum") is not None:
                builtin_gpu.append("cuquantum")
        if "gpu" in builtin_gpu_by_name:
            builtin_gpu.append(builtin_gpu_by_name["gpu"])
        else:
            builtin_gpu.append("gpu")
        gpu_defaults = custom_gpu + tuple(builtin_gpu)
        verified_bases: set[frozenset[str]] = set()
        is_expectation = task == "expectations"
        is_sampling = task == "sampling"
        is_density = task == "density"
        is_statevector = task == "statevector"

        for device in (
            *devices,
            *(native_gpu or gpu_defaults),
            *(native_cpu or ("cpu",)),
            *_extra_devices,
        ):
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
                if not callable(getattr(device, method_name, None)):
                    raise ValidationError(f"No {task} interface.")
                if is_expectation and not caps.native_expectations:
                    raise ValidationError("No native expectation interface.")
                if sparse and not caps.sparse_observables:
                    raise ValidationError("Backend requires dense observables.")
                if is_sampling and not caps.native_sampling:
                    raise ValidationError("No native sampling interface.")
                if is_sampling and caps.device_type != "CPU" and max_circuit_clbits > clbit_budget:
                    raise ResourceError(
                        "The native sampler's full classical strings exceed the budget."
                    )
                if is_density and not caps.density_matrix:
                    raise ValidationError("No density matrix interface.")
                if is_expectation and self.require_exact and not caps.exact_expectations:
                    raise ValidationError("Exact expectations are required by this policy.")

                gates = caps.gates
                basis_verified = gates in verified_bases or (
                    type(device) is AdaptiveBackend
                    and gates == UNITARY_GATES
                    and not any(summary.has_blocks for summary in summaries)
                )
                if (
                    caps.max_qubits is None or max_circuit_qubits <= caps.max_qubits
                ) and not any_has_effects:
                    if not basis_verified:
                        for circuit, summary in zip(unique_circuits, summaries, strict=True):
                            if not _is_decomposable_fast(summary, gates, UNITARY_GATES):
                                decompose(circuit, basis=gates)
                        verified_bases.add(gates)
                else:
                    for circuit, summary in zip(unique_circuits, summaries, strict=True):
                        if caps.max_qubits is not None and circuit.num_qubits > caps.max_qubits:
                            raise ResourceError("Circuit exceeds the device's physical width.")
                        if summary.has_effects:
                            check_effects(circuit, device, expectation=is_expectation)
                            if is_statevector:
                                raise ValidationError(
                                    "Effects do not have a single pure output state."
                                )
                        if not basis_verified and not _is_decomposable_fast(
                            summary, gates, UNITARY_GATES
                        ):
                            decompose(circuit, basis=gates)
                    if not basis_verified:
                        verified_bases.add(gates)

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
                    caps.device_type,
                    True,
                    "Available and supports the requested task and resource policy.",
                )
            )
            eligible.append(device)
            if _collect:
                continue
            return DispatchPlan(device.name, caps.device_type, task, tuple(candidates), device)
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


def _feedback_key(device, request, shots, *, rows=None, _signature=None):
    # Shape/resource class, not parameter values or user data. Profile sources
    # distinguish layouts and calibration regimes chosen by a quote callback.
    width, digest_hex = _request_feedback_signature(request) if _signature is None else _signature
    if rows is None:
        rows = max(len(request.circuits), request.workload.batch_size or 0)
    return device.name, request.task, width, digest_hex, rows.bit_length(), shots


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

    def _quote(self, device, request, *, _signature=None):
        profile = self.profiles.get(device.name, getattr(device, "execution_profile", None))
        if callable(profile):
            profile = _preflight(device, lambda: profile(request))
        if profile is None:
            raise ResourceError("No workload cost/quality profile; QPU capability is not a quote.")
        if not isinstance(profile, ExecutionProfile):
            raise ValidationError("Quote callbacks must return ExecutionProfile.")
        caps = device.capabilities
        if caps.device_type == "QPU" and (
            profile.queue_seconds is None
            or profile.cost_per_second is None
            or profile.noise_bias is None
        ):
            raise ResourceError("QPU quotes require explicit queue, pricing and noise estimates.")
        if self.ledger is not None and profile.cost_per_second is None:
            raise ResourceError("Spending admission requires explicit pricing.")
        exact = request.task in {"statevector", "density"} or (
            request.task == "expectations" and caps.exact_expectations
        )
        adjustable = request.task == "expectations" and callable(
            getattr(device, "with_shots", None)
        )
        if caps.device_type not in request.workload.native_devices:
            request = replace(
                request, workload=replace(request.workload, native_gradient_evaluations=None)
            )
        cost = estimate_cost(
            profile, request, self.policy, exact=exact, adjustable_shots=adjustable
        )
        signature = _request_feedback_signature(request) if _signature is None else _signature
        key = (*_feedback_key(device, request, cost.shots, _signature=signature), profile.source)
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
            corrected = self._phase_feedback(
                device, profile, request, cost, exact, _signature=signature
            )
        check_cost(corrected, self.policy)
        if (
            self.ledger is not None
            and self.ledger.reserved + corrected.upper_cost > self.ledger.limit
        ):
            raise ResourceError("Forecast exceeds the remaining session spending budget.")
        return profile, corrected, key, cost

    def _phase_feedback(self, device, profile, request, cost, exact, *, _signature=None):
        """Correct known sequential call phases using their own observed batch classes."""
        signature = _request_feedback_signature(request) if _signature is None else _signature
        seconds = request.workload.steps * request.workload.classical_seconds_per_step
        uncertainty = 1 + self.policy.risk_sigma * profile.relative_uncertainty
        upper = seconds * uncertainty
        observations = {}
        for rows, repeats, (wall, *_) in _execution_phases(profile, request, exact, cost.shots):
            key = (
                *_feedback_key(device, request, cost.shots, rows=rows, _signature=signature),
                profile.source,
            )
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
            _validated=True,
        )
        if only_backend is not None:
            if not isinstance(only_backend, str):
                raise ValidationError("only_backend must be a backend name.")
            matched = tuple(d for d in devices if d.name == only_backend)
            if not matched and not any(c.backend == only_backend for c in admission):
                try:
                    from .backends import get_backend

                    explicit_dev = get_backend(only_backend)
                except Exception:
                    explicit_dev = None
                if explicit_dev is not None:
                    probe_devices, probe_adm = super().plan(
                        circuits,
                        task=task,
                        observables=observables,
                        options=options,
                        native_candidates=native_candidates,
                        allowed_devices=allowed_devices,
                        _collect=True,
                        _validated=True,
                        _extra_devices=(explicit_dev,),
                    )
                    matched = tuple(d for d in probe_devices if d.name == only_backend)
                    admission = (
                        *admission,
                        *(c for c in probe_adm if c.backend == only_backend),
                    )
            devices = matched
        request = SchedulingRequest(circuits, observables, task, options, work, shots)
        signature = _request_feedback_signature(request) if devices else None
        candidates = list(admission)
        by_name = {c.backend: i for i, c in enumerate(candidates)}
        quoted, costs, unprofiled = [], [], []
        constrained = (
            self.policy.require_profiles
            or self.ledger is not None
            or self.policy.max_cost is not None
            or self.policy.max_seconds is not None
            or self.policy.max_rmse is not None
        )
        for device in devices:
            try:
                profile, cost, key, _ = self._quote(device, request, _signature=signature)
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
    __slots__ = ("backend", "scheduler", "profile", "task", "observables", "shots")

    def __init__(self, backend, scheduler, profile, task, observables, shots):
        self.backend, self.scheduler, self.profile = backend, scheduler, profile
        self.task, self.observables, self.shots = task, observables, shots

    def __getattr__(self, name):
        if name in _OBSERVED_PASSTHROUGH_ATTRS:
            return getattr(self.backend, name)
        if name in _OBSERVED_BATCH_METHODS and callable(getattr(self.backend, name, None)):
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
        expectation = method == "submit_expectations"
        is_run_batch = method == "run_batch"
        for circuit in _dedupe_circuits(circuits):
            if circuit.parameters:
                raise ValidationError("Submission requires fully bound circuits.")
            summary = _get_circuit_summary(circuit)
            if summary.has_effects:
                if is_run_batch:
                    raise ValidationError("Statevector batches require unitary circuits.")
                check_effects(circuit, self.backend, expectation=expectation)
        if expectation:
            args = (
                _observables(args[0], circuits, allow_sparse=self.capabilities.sparse_observables),
            )
        elif method == "submit_samples":
            args = (validate_shots(args[0]),)
        return self._invoke(method, circuits, circuits, *args, options=options)

    @compute_operation
    def _invoke(self, method, circuits, *args, options, callback=None, retry=False):
        from .recovery import PendingJob

        task = _METHOD_TO_TASK.get(method, self.task)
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
            max_batch = profile.max_batch_size
            n_circuits = len(circuits)
            chunks = [circuits[i : i + max_batch] for i in range(0, n_circuits, max_batch)]
            n_chunks = len(chunks)
            seeds = (
                [None] * n_chunks
                if options.seed is None
                else [
                    int(seed.generate_state(1)[0])
                    for seed in np.random.SeedSequence(options.seed).spawn(n_chunks)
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
            variable = max(0, cost.upper_cost - n_chunks * job)
            charges = [job + variable * (len(chunk) / n_circuits) for chunk in chunks[:-1]]
            charges.append(max(0, cost.upper_cost - sum(charges)))
        except BaseException:
            if ledger is not None:
                ledger._release_unsubmitted(cost.upper_cost)
            raise

        def execute(index):
            with nullcontext() if gpu is None else torch.cuda.device(gpu):
                return implementation(chunks[index], *args[1:], options=locals_[index])

        entered = set()
        entered_lock = Lock()

        def submit(index):
            with entered_lock:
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

        indices = range(n_chunks)
        calls = [partial(copy_context().run, submit, i) for i in indices]
        pending = PendingBatch([partial(copy_context().run, resume, i) for i in indices], combine)
        try:
            if profile.concurrency == 1:
                for i, call in enumerate(calls):
                    pending.take(i, call)
            else:
                with ThreadPoolExecutor(max_workers=min(profile.concurrency, n_chunks)) as pool:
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
        if not circuits:
            import numpy as np

            return np.empty((0, len(observables)), dtype=float)
        return self._invoke("expectations_batch", circuits, circuits, observables, options=options)

    def sample_batch(self, circuits, shots, *, options):
        shots, circuits = validate_shots(shots), _as_tuple(circuits, "circuits")
        if not circuits:
            return []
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
