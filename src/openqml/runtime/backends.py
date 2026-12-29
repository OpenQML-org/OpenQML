"""An explicit, local backend registry. Registering never imports or executes a plugin."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import get_close_matches
from threading import RLock
from typing import Protocol, runtime_checkable

import numpy as np

from ..compute.kernel import memory_budget, resolve_branch_limit
from ..errors import ResourceError, ValidationError
from ..ir.core import UNITARY_GATES, Circuit, integer

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackendCapabilities:
    """Execution features, including an explicit contract for expectation reuse.

    deterministic_expectations means identical bound circuits and options have
    identical readouts independent of batch composition or execution order.
    Sampling and stateful estimators leave it disabled.
    sparse_observables admits SparsePauliString and SparseHamiltonian readouts.
    """

    gates: frozenset[str] = UNITARY_GATES
    max_qubits: int | None = None
    native_expectations: bool = False
    native_sampling: bool = False
    mid_circuit_measurements: bool = False
    density_matrix: bool = False
    channels: bool = False
    reset: bool = False
    classical_control: bool = False
    measurement_expectations: bool = False
    deterministic_expectations: bool = False
    device_type: str = "CPU"
    exact_expectations: bool = False
    bounded_expectations: bool = True
    runtime_loops: bool = False
    sparse_observables: bool = False
    runtime_index_checks: bool = False
    classical_writes: bool = False

    def __post_init__(self):
        if any(
            type(value) is not bool
            for value in (
                self.native_expectations,
                self.native_sampling,
                self.mid_circuit_measurements,
                self.density_matrix,
                self.channels,
                self.reset,
                self.classical_control,
                self.measurement_expectations,
                self.deterministic_expectations,
                self.exact_expectations,
                self.bounded_expectations,
                self.runtime_loops,
                self.runtime_index_checks,
                self.classical_writes,
                self.sparse_observables,
            )
        ):
            raise ValidationError("Backend capability flags must be booleans.")
        if self.exact_expectations and not self.bounded_expectations:
            raise ValidationError("Exact expectations must obey observable spectral bounds.")
        if not isinstance(self.device_type, str) or self.device_type not in {"QPU", "GPU", "CPU"}:
            raise ValidationError("Backend device_type must be QPU, GPU or CPU.")
        if isinstance(self.gates, (str, bytes)):
            raise ValidationError("Provide a collection of backend gate names.")
        try:
            gates = frozenset(self.gates)
        except TypeError as exc:
            raise ValidationError("Provide a collection of backend gate names.") from exc
        if not gates or gates - UNITARY_GATES:
            raise ValidationError("Backend gates must be known unitary gate names.")
        if self.max_qubits is not None:
            integer(self.max_qubits, "backend max_qubits", 1)
        object.__setattr__(self, "gates", gates)


@dataclass(frozen=True)
class ExecutionOptions:
    max_qubits: int | None = None
    max_memory_mb: float | None = None
    seed: int | None = None
    max_branches: int | None = None

    @classmethod
    def for_statevector(cls, max_memory_mb, *, batch_size=1, max_qubits=None, seed=None):
        """Derive an explicit width cap from four complex128 state buffers per row.

        This policy sizes a dense
        unitary workload; density branches, local matrices and autodiff tapes
        have separate costs. Every execution still checks its actual resources.
        """

        budget = memory_budget(max_memory_mb)
        count = integer(batch_size, "batch_size", 1)
        if budget <= 0:
            raise ValidationError(
                "max_memory_mb must be positive.",
                hint="Pass a positive memory limit in megabytes, e.g. max_memory_mb=256.",
            )
        numerator, denominator = budget.as_integer_ratio()
        capacity = (numerator << 20) // (denominator * 4 * 16 * count)
        width = capacity.bit_length() - 1
        if max_qubits is not None:
            width = min(width, integer(max_qubits, "max_qubits", 1))
        if width < 1:
            raise ResourceError(
                (
                    f"Memory budget ({budget:g} MB for batch_size={count}) is too small "
                    f"to allocate a state buffer."
                ),
                hint="Increase max_memory_mb or reduce batch_size.",
            )
        return cls(width, budget, seed)

    def __post_init__(self):
        if self.max_qubits is not None:
            integer(self.max_qubits, "max_qubits", 1)
        object.__setattr__(self, "max_memory_mb", memory_budget(self.max_memory_mb))
        if self.seed is not None:
            integer(self.seed, "seed")
        object.__setattr__(
            self, "max_branches", resolve_branch_limit(self.max_branches, self.max_memory_mb)
        )


@runtime_checkable
class StatevectorBackend(Protocol):
    """Receive a bound, barrier-free unitary circuit and return a q0-MSB state.

    Adapters must preserve the full complex phase. Validation, basis lowering,
    terminal sampling and bit formatting are owned by execute(). Backends may
    use options.seed; any other stochastic state evolution is outside this contract.
    """

    name: str
    capabilities: BackendCapabilities

    def run(self, circuit: Circuit, *, options: ExecutionOptions) -> np.ndarray: ...


@runtime_checkable
class ExpectationBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    def expectations_batch(
        self, circuits, observables, *, options: ExecutionOptions
    ) -> np.ndarray: ...


@runtime_checkable
class SamplingBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    def sample_batch(
        self, circuits, shots: int, *, options: ExecutionOptions
    ) -> list[dict[str, int]]: ...


@runtime_checkable
class DensityMatrixBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    def run_density(self, circuit: Circuit, *, options: ExecutionOptions) -> np.ndarray: ...


def _has_mid_measurement(circuit):
    summaries, stack = {}, [(circuit, False)]
    while stack:
        body, ready = stack.pop()
        key = id(body)
        if key in summaries:
            continue
        if not ready:
            stack.append((body, True))
            stack.extend((child, False) for op in body.operations for child in op.blocks)
            continue
        measured, middle = False, False
        for op in body.operations:
            if op.name == "measure":
                measured = True
            elif op.name not in {"barrier", "classical_set", "break_loop", "continue_loop"}:
                if measured:
                    middle = True
                    break
                for child in op.blocks:
                    seen, inside = summaries[id(child)]
                    measured |= seen
                    middle |= inside or bool(seen and op.name == "while_loop")
        summaries[key] = measured, middle
    return summaries[id(circuit)][1]


def check_effects(circuit, device, *, expectation=False):
    from ..ir.core import CHANNEL_GATES

    caps = device.capabilities
    projective = (
        expectation
        and circuit.has_measurements
        and not caps.measurement_expectations
        and caps.density_matrix
        and caps.channels
        and all(op.name not in {"if_else", "while_loop"} for op in circuit._unique_operations())
    )
    if not caps.mid_circuit_measurements and not projective and _has_mid_measurement(circuit):
        raise ValidationError(
            f"Backend {device.name!r} does not support mid-execution measurements.",
            hint="Use backend='auto' or backend='numpy' for mid-execution measurements.",
        )
    if (
        expectation
        and circuit.has_measurements
        and not caps.measurement_expectations
        and not projective
    ):
        raise ValidationError(
            f"Backend {device.name!r} does not support exact feedback expectation readouts.",
            hint="Use backend='numpy' or ShotBackend for circuits with measurement feedback.",
        )
    for op in circuit._unique_operations():
        if op.name in CHANNEL_GATES and not caps.channels:
            raise ValidationError(
                f"Backend {device.name!r} does not support noisy channels.",
                hint="Use backend='auto' or backend='numpy' for noisy execution.",
            )
        if op.name == "reset" and not caps.reset:
            raise ValidationError(
                f"Backend {device.name!r} does not support reset operations.",
                hint="Use backend='auto' or backend='numpy'.",
            )
        if op.name in {"while_loop", "break_loop", "continue_loop"} and not caps.runtime_loops:
            raise ValidationError(
                f"Backend {device.name!r} does not support dynamic runtime loops.",
                hint="Use backend='numpy' for dynamic control-flow loops.",
            )
        if op.name == "if_else" and not caps.classical_control:
            raise ValidationError(
                f"Backend {device.name!r} does not support conditional control flow.",
                hint="Use backend='numpy' for conditional branching.",
            )
        if op.name == "classical_set" and not (
            device.capabilities.classical_writes or device.capabilities.classical_control
        ):
            raise ValidationError(
                f"Backend {device.name!r} does not support classical register writes.",
                hint="Use backend='numpy'.",
            )
        if op.name == "index_error" and not device.capabilities.runtime_index_checks:
            raise ValidationError(
                f"Backend {device.name!r} cannot raise a runtime index error.",
                hint="Use backend='numpy'.",
            )


@dataclass(frozen=True)
class _LocalBackend:
    name: str
    capabilities: BackendCapabilities = BackendCapabilities(deterministic_expectations=True)

    def run(self, circuit, *, options):
        from ..sim.dense import _external_state, _resource_check, statevector

        if self.name == "numpy":
            return statevector(
                circuit,
                backend="numpy",
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
            )
        _resource_check(circuit, options.max_qubits, options.max_memory_mb)
        return _external_state(circuit, self.name)

    def run_density(self, circuit, *, options):
        if self.name == "numpy":
            from ..sim.density import density_matrix

            return density_matrix(
                circuit,
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
            )
        from ..sim.density import _resource_check, external_density
        from ..sim.planning import plan_density

        plan = plan_density(circuit, max_branches=options.max_branches)
        _resource_check(
            circuit, options.max_qubits, options.max_memory_mb, branches=plan.peak_branches
        )
        return external_density(circuit, self.name)


_BUILTIN_NAMES = frozenset(
    {
        "numpy",
        "qiskit",
        "pennylane",
        "cirq",
        "aer",
        "aer-mps",
        "aer-density",
        "aer-stabilizer",
        "cirq-density",
        "auto",
        "cpu",
        "gpu",
        "cuquantum",
        "mps",
        "stabilizer",
        "stim",
    }
)
_NUMPY_BACKEND = _LocalBackend(
    "numpy",
    BackendCapabilities(
        density_matrix=True,
        channels=True,
        reset=True,
        classical_control=True,
        runtime_loops=True,
        runtime_index_checks=True,
        mid_circuit_measurements=True,
        measurement_expectations=True,
        deterministic_expectations=True,
    ),
)
_SDK_CAPABILITIES = BackendCapabilities(
    density_matrix=True, channels=True, reset=True, deterministic_expectations=True
)
_REGISTRY = {
    "numpy": _NUMPY_BACKEND,
    **{name: _LocalBackend(name, _SDK_CAPABILITIES) for name in ("qiskit", "pennylane", "cirq")},
}
_LOCK = RLock()


def _validate_backend(backend):
    if (
        not isinstance(getattr(backend, "name", None), str)
        or not re.fullmatch(r"[a-z][a-z0-9_-]*", backend.name)
        or not isinstance(getattr(backend, "capabilities", None), BackendCapabilities)
    ):
        raise ValidationError(
            "A backend needs a lowercase name and BackendCapabilities.",
            hint=(
                "Use a lowercase alphanumeric name (e.g. 'my_backend') and a "
                "BackendCapabilities instance."
            ),
        )
    capabilities = backend.capabilities
    states = callable(getattr(backend, "run", None))
    expectations = callable(getattr(backend, "expectations_batch", None))
    sampling = callable(getattr(backend, "sample_batch", None))
    if capabilities.native_expectations and not expectations:
        raise ValidationError("native_expectations requires expectations_batch().")
    if capabilities.native_sampling and not sampling:
        raise ValidationError("native_sampling requires sample_batch().")
    if capabilities.density_matrix and not callable(getattr(backend, "run_density", None)):
        raise ValidationError("density_matrix requires run_density().")
    if not (
        states
        or (capabilities.density_matrix and callable(getattr(backend, "run_density", None)))
        or (expectations and capabilities.native_expectations)
        or (sampling and capabilities.native_sampling)
    ):
        raise ValidationError(
            "A backend needs a statevector, density, expectation or sampling implementation."
        )
    return backend


def register_backend(backend: StatevectorBackend, *, replace=False) -> None:
    """Explicitly register an instance. Built-in names are protected."""
    _validate_backend(backend)
    with _LOCK:
        if backend.name in _BUILTIN_NAMES:
            raise ValidationError("Built-in backend names cannot be replaced.")
        if backend.name in _REGISTRY and not replace:
            raise ValidationError(
                f"Backend {backend.name!r} is already registered.",
                hint="Pass replace=True to overwrite an existing custom backend.",
            )
        _REGISTRY[backend.name] = backend


def unregister_backend(name: str) -> StatevectorBackend:
    if not isinstance(name, str):
        raise ValidationError(
            f"Backend name must be a string; got {type(name).__name__}.",
        )
    with _LOCK:
        if name in _BUILTIN_NAMES or name not in _REGISTRY:
            raise ValidationError("Only an existing custom backend can be unregistered.")
        return _REGISTRY.pop(name)


def list_backends() -> tuple[str, ...]:
    """Return registered names; built-in implementations load on first selection."""
    with _LOCK:
        return tuple(sorted(set(_REGISTRY) | _BUILTIN_NAMES))


def auto_select_backend(*, prefer_gpu: bool = True, fallback: str = "cpu") -> StatevectorBackend:
    """Automatically choose the best available local backend without requiring manual simulator
    selection.

    Degrades cleanly from a requested, available GPU runtime to adaptive CPU/SIMD
    and finally to the pure-NumPy backend if optional packages are unavailable.
    """
    if not isinstance(prefer_gpu, bool):
        raise ValidationError("prefer_gpu must be a boolean.")
    if not isinstance(fallback, str) or fallback not in {"cpu", "numpy", "auto"}:
        raise ValidationError(
            f"fallback must be one of ('cpu', 'numpy', 'auto'); got {fallback!r}."
        )
    if prefer_gpu:
        with _LOCK:
            custom_gpus = sorted(
                (d for d in _REGISTRY.values() if d.capabilities.device_type == "GPU"),
                key=lambda d: d.name,
            )
        for custom_gpu in custom_gpus:
            try:
                if getattr(custom_gpu, "is_available", lambda: True)():
                    return custom_gpu
            except Exception as exc:
                _LOGGER.debug("Custom GPU backend %r unavailable: %s", custom_gpu.name, exc)

        # The lazy hardware report is only a hint: nvidia-smi can be absent in
        # containers or installed on machines without an accessible GPU.
        # Explicit automatic selection should probe the actual runtime.
        for candidate_name in ("cuquantum", "gpu"):
            try:
                gpu = get_backend(candidate_name)
                if gpu.is_available():
                    return gpu
                _LOGGER.debug("GPU backend %r reported unavailable; trying next.", candidate_name)
            except Exception as exc:
                _LOGGER.debug("GPU backend %r initialization failed: %s", candidate_name, exc)
    try:
        return get_backend(fallback)
    except Exception as exc:
        _LOGGER.debug("Fallback backend %r unavailable; degrading to 'numpy': %s", fallback, exc)
        return get_backend("numpy")


def _make_builtin(backend):
    # Imports run outside the registry lock. Modules may themselves consult
    # the registry during initialization.
    if backend == "mps":
        from ..sim._mps import MPSBackend

        return MPSBackend()
    if backend == "stabilizer":
        from ..sim._stabilizer import StabilizerBackend

        return StabilizerBackend()
    if backend == "stim":
        from ..sim._stim import StimBackend

        return StimBackend()
    if backend == "auto":
        from .scheduler import CostAwareBackend

        return CostAwareBackend()
    if backend == "cpu":
        from ..sim.adaptive import AdaptiveBackend

        return AdaptiveBackend(name="cpu")
    if backend == "gpu":
        from ..sim._cuda import CUDABackend

        return CUDABackend()
    if backend == "cuquantum":
        from ..sim._cuquantum import CuQuantumBackend

        return CuQuantumBackend()
    if backend in {"aer", "aer-mps", "aer-density", "aer-stabilizer"}:
        from ..interop.aer import AerBackend

        method = {
            "aer": "statevector",
            "aer-mps": "matrix_product_state",
            "aer-density": "density_matrix",
            "aer-stabilizer": "stabilizer",
        }[backend]
        return AerBackend(name=backend, method=method)
    if backend == "cirq-density":
        from ..interop.providers import CirqDensityBackend

        return CirqDensityBackend()
    registered = list_backends()
    matches = get_close_matches(backend, registered, n=1, cutoff=0.5)
    suggestion = f" Did you mean {matches[0]!r}?" if matches else ""
    raise ValidationError(
        f"Unknown backend {backend!r}.{suggestion} Registered: {registered}.",
        hint="Use backend='auto' for automatic hardware selection.",
    )


def get_backend(backend: str | StatevectorBackend) -> StatevectorBackend:
    if isinstance(backend, str) and backend == "auto":
        from .scheduler import _RUNTIME_CONTEXT

        scoped = _RUNTIME_CONTEXT.get()
        if scoped is not None:
            return _validate_backend(scoped)
    if not isinstance(backend, str):
        return _validate_backend(backend)
    with _LOCK:
        cached = _REGISTRY.get(backend)
    if cached is not None:
        return cached
    device = _make_builtin(backend)
    with _LOCK:
        return _REGISTRY.setdefault(backend, device)
