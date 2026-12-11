"""Bounded, inspectable selection of exact floating-point readout algorithms."""

import json
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import ConversionError, MissingDependencyError, ResourceError, ValidationError
from ..ir.compiler import _check_circuit_limits
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities


def _available_memory():
    """Observe host availability and the remaining container limit when present."""
    import psutil

    available = int(psutil.virtual_memory().available)
    for limit_path, used_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            limit = int(Path(limit_path).read_text().strip())
            used = int(Path(used_path).read_text().strip())
        except (OSError, ValueError):
            continue
        if 0 < limit < 1 << 60:
            available = min(available, max(0, limit - used))
    return available


def _budget(value):
    if value is None:
        available = _available_memory()
        budget = min(4096, available // (4 * 2**20))
        if budget < 1:
            raise ResourceError("Available memory cannot support the automatic working budget.")
        return float(budget), "quarter_available_host_or_container_memory_capped_at_4_GiB"
    value = real(value)
    if value <= 0:
        raise ValidationError("max_memory_mb must be positive.")
    return value, "explicit"


def _fits(exponent, budget, coefficient=1):
    numerator, denominator = budget.as_integer_ratio()
    capacity = (numerator << 20) // denominator
    return coefficient <= capacity >> exponent


def _dense_readouts(observables, width, budget):
    sparse = sum(
        len(_pauli_terms(obs))
        for obs in observables
        if isinstance(obs, (SparsePauliString, SparseHamiltonian))
    )
    if not sparse:
        return observables
    if sparse * (3 * width + 256) > get_compute_kernel()._prepare_budget(budget).max_bytes:
        raise ResourceError("Adaptive Pauli readouts exceed the working-memory budget.")

    def word(term):
        labels = width * bytearray(b"I")
        for site, label in term.sites:
            labels[site] = ord(label)
        return PauliString(labels.decode("ascii"), term.coefficient)

    output = []
    for obs in observables:
        if isinstance(obs, SparsePauliString):
            obs = word(obs)
        elif isinstance(obs, SparseHamiltonian):
            obs = Hamiltonian(tuple(word(term) for term in obs.terms))
        output.append(obs)
    return tuple(output)


def _dense_bytes(width, density=False, itemsize=16):
    exponent = (2 if density else 1) * width + 6
    return ((1 << exponent) // 16) * itemsize if exponent < 63 else None


def _gpu_status(device=None):
    """Check the installed native tensor runtime; a CPU wheel needs no GPU extra."""
    from ..interop.adapters._common import dependency

    try:
        torch = dependency("torch", "torch")
    except MissingDependencyError:
        return False, 0
    available = getattr(getattr(torch, "cuda", None), "is_available", None)
    try:
        if not callable(available) or not available():
            return False, 0
    except (RuntimeError, OSError, ValueError):
        return False, 0
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return False, 0
    return True, int(free)


@dataclass(frozen=True)
class ExecutionCandidate:
    method: str
    eligible: bool
    reason: str
    working_bytes: int | None = None


@dataclass(frozen=True)
class AdaptivePlan:
    circuit: object = field(repr=False)
    observables: tuple = field(repr=False)
    selected_method: str | None
    max_memory_mb: float
    memory_policy: str
    max_qubits: int | None
    max_branches: int
    candidates: tuple[ExecutionCandidate, ...]
    mps_profile: dict | None
    _pauli: object = field(default=None, repr=False, compare=False)
    _runner: object = field(default=None, repr=False, compare=False)
    dense_device: str = "CPU"
    _components: object = field(default=None, repr=False, compare=False)
    _tensor: object = field(default=None, repr=False, compare=False)
    _stabilizer_values: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def supported(self):
        return self.selected_method is not None

    def to_dict(self):
        return {
            "scope": "declared_expectations_from_zero_state",
            "selected_method": self.selected_method,
            "device": None
            if not self.supported
            else "GPU"
            if self.selected_method == "statevector-gpu"
            else "CPU",
            "requested_dense_device": self.dense_device,
            "supported": self.supported,
            "num_qubits": self.circuit.num_qubits,
            "max_qubits": self.max_qubits,
            "max_memory_mb": self.max_memory_mb,
            "memory_policy": self.memory_policy,
            "exactness": "no_intentional_truncation_or_shot_approximation; "
            "floating_point_roundoff_remains",
            "memory_guarantee": "representation_admission_model_not_process_RSS_limit",
            "mps_profile": self.mps_profile,
            "component_profile": None if self._components is None else self._components.to_dict(),
            "tensor_profile": None if self._tensor is None else self._tensor.to_dict(),
            "candidates": [asdict(candidate) for candidate in self.candidates],
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def raise_for_errors(self):
        if not self.supported:
            details = "; ".join(f"{c.method}: {c.reason}" for c in self.candidates)
            raise ResourceError(f"No admitted exact execution method. {details}")

    def evaluate(self, bindings=None, *, backend="numpy", like=None, batch_shape=None):
        self.raise_for_errors()
        if backend not in {"numpy", "torch", "jax"}:
            raise ValidationError("Evaluation backend must be numpy, torch or jax.")
        if self.selected_method == "pauli":
            return self._pauli.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if self.selected_method == "stabilizer":
            from .pauli import _prepare_bindings

            ops, local, shape = _prepare_bindings(
                bindings, backend, like, batch_shape, set(self.circuit.parameters), ()
            )
            if (
                8 * max(1, math.prod(shape)) * (len(local) + len(self.observables))
                > memory_budget(self.max_memory_mb) * 2**20
            ):
                raise ResourceError("Stabilizer readout batch exceeds max_memory_mb.")
            values = ops.array(self._stabilizer_values, real_value=True)
            for parameter in local.values():
                values = values + parameter[..., None] * 0
            return ops.xp.broadcast_to(values, shape + (len(self.observables),))
        if self.selected_method == "components":
            return self._components.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if self.selected_method == "tensor-network":
            return self._tensor.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if self.selected_method == "density":
            from .dense import _TensorOps
            from .density import _expectations_from_density, density_matrix

            rho = density_matrix(
                self.circuit,
                bindings,
                backend=backend,
                like=like,
                max_qubits=self.circuit.num_qubits,
                max_memory_mb=self.max_memory_mb,
                max_branches=self.max_branches,
                batch_shape=batch_shape,
            )
            ops = _TensorOps(backend, rho.real if like is None else like)
            return _expectations_from_density(rho, self.observables, self.circuit.num_qubits, ops)
        if self.selected_method == "statevector":
            from .dense import expectations

            return expectations(
                self.circuit,
                self.observables,
                bindings,
                backend=backend,
                like=like,
                max_qubits=self.circuit.num_qubits if self.max_qubits is None else self.max_qubits,
                max_memory_mb=self.max_memory_mb,
                max_branches=self.max_branches,
                batch_shape=batch_shape,
            )
        if self.selected_method == "statevector-gpu":
            import torch

            from ..runtime.backends import get_backend
            from ._cuda import _cuda_native_context
            from .dense import expectations

            if backend not in {"numpy", "torch"}:
                raise ValidationError(
                    "CUDA dense plans support numpy output or native torch autodiff."
                )
            if like is None:
                from .dense import _TensorOps

                native = tuple(v for v in (bindings or {}).values() if isinstance(v, torch.Tensor))
                if native:
                    context = _TensorOps("torch", binding_values=native)
                    like = torch.empty((), device=context.device, dtype=context.real_dtype)
                else:
                    like = _cuda_native_context(get_backend("gpu"))
            if not isinstance(like, torch.Tensor) or like.device.type != "cuda":
                raise ValidationError("CUDA plans require a CUDA tensor context.")
            available, free = _gpu_status(like.device)
            if not available or free <= 0:
                raise ResourceError(
                    "Free CUDA memory changed after planning; re-plan the execution."
                )
            with torch.no_grad() if backend == "numpy" else nullcontext():
                values = expectations(
                    self.circuit,
                    self.observables,
                    bindings,
                    backend="torch",
                    like=like,
                    max_qubits=self.circuit.num_qubits,
                    max_memory_mb=min(self.max_memory_mb, free / (2 * 2**20)),
                    batch_shape=batch_shape,
                )
            return values if backend == "torch" else values.detach().cpu().numpy()
        if backend != "numpy" or like is not None:
            raise ValidationError(
                "The selected MPS executor returns numerical readouts; "
                "use a numerical gradient bridge, or choose pauli/statevector for native autodiff."
            )
        from .batch import expectations_batch
        from .pauli import _prepare_bindings

        parameters = frozenset(self.circuit.parameters)
        _, local, shape = _prepare_bindings(
            bindings, "numpy", None, batch_shape, parameters, parameters
        )
        rows = math.prod(shape)
        get_compute_kernel().admit(
            rows * (1 + len(local) + len(self.observables)), self.max_memory_mb
        )
        columns = {name: np.broadcast_to(value, shape).flat for name, value in local.items()}
        values = expectations_batch(
            self.circuit,
            self.observables,
            [{name: column[i] for name, column in columns.items()} for i in range(rows)],
            backend=self._runner,
            max_qubits=self.max_qubits,
            max_memory_mb=self.max_memory_mb,
            max_branches=self.max_branches,
        )
        return values.reshape(shape + (len(self.observables),))


def plan_execution(
    circuit,
    observables,
    *,
    method="auto",
    max_memory_mb=None,
    max_qubits=None,
    max_branches=256,
    max_operations=100_000,
    max_work=1_000_000,
    max_pauli_terms=4096,
    max_bond_dimension=256,
    device="CPU",
):
    """Plan before allocating quantum states; selection is inspectable and bounded.

    Automatic memory uses one quarter of observed host/container availability,
    capped at 4 GiB. No fixed source-width ceiling applies unless requested.
    MPS admission uses structural upper bounds and disables truncation. It can
    reject circuits whose actual bond ranks would be lower. Selection never
    retries an execution failure with an unbudgeted algorithm.
    """
    from .batch import _observables
    from .pauli import PauliPlan
    from .planning import plan_density

    allowed = {
        "auto",
        "pauli",
        "stabilizer",
        "mps",
        "statevector",
        "density",
        "components",
        "tensor-network",
    }
    if (
        not isinstance(method, str)
        or method not in allowed
        or not isinstance(device, str)
        or device not in {"CPU", "GPU", "auto"}
    ):
        raise ValidationError("Unknown execution method or device (CPU, GPU, auto).")
    _check_circuit_limits(circuit, max_operations=max_operations)
    integer(max_work, "max_work", 1)
    integer(max_pauli_terms, "max_pauli_terms", 1)
    integer(max_bond_dimension, "max_bond_dimension", 1)
    integer(max_branches, "max_branches", 1)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
    observables = _observables(observables, [circuit], allow_sparse=True)
    terms = sum(len(_pauli_terms(observable)) for observable in observables)
    if terms * (1 + circuit.num_qubits) > max_work:
        raise ResourceError("Readout descriptions exceed max_work.")
    explicit_width = max_qubits is not None and circuit.num_qubits > max_qubits
    budget, policy = (
        (0.0, "not_queried_after_explicit_width_rejection")
        if explicit_width and max_memory_mb is None
        else _budget(max_memory_mb)
    )
    candidates, selected, pauli, runner, mps_profile = [], None, None, None, None
    if budget:
        budget = memory_budget(budget)
    components = None
    tensor = None
    stabilizer_values = None
    deferred_stabilizer = False
    if explicit_width:
        candidates.append(
            ExecutionCandidate(method, False, "Source exceeds the explicit max_qubits limit.")
        )
    elif device == "GPU" and (method not in {"auto", "statevector"} or circuit.has_effects):
        candidates.append(
            ExecutionCandidate(method, False, "GPU planning requires a unitary statevector route.")
        )
    elif circuit.has_effects and method in {"statevector", "tensor-network"}:
        candidates.append(
            ExecutionCandidate(method, False, f"{method} requires a unitary circuit.")
        )
    else:
        if device == "GPU":
            method = "statevector"
        observables = _dense_readouts(observables, circuit.num_qubits, budget)
        unitary = not circuit.has_effects
        if method in {"auto", "stabilizer"}:
            from ._stabilizer import readout_workspace, supported

            workspace = readout_workspace(circuit.num_qubits, terms)
            work = terms * circuit.num_qubits + len(circuit.operations) * ((terms + 63) // 64)
            eligible = (
                unitary
                and supported(circuit)
                and workspace <= memory_budget(budget) * 2**20
                and work <= max_work
            )
            candidates.append(
                ExecutionCandidate(
                    "stabilizer",
                    eligible,
                    "Bit-packed exact Clifford readouts fit the work and memory budget."
                    if eligible
                    else "Requires named Clifford gates and sufficient work and memory budgets.",
                    workspace,
                )
            )
            if eligible:
                if method == "stabilizer" or circuit.num_qubits >= 64 or len(observables) >= 16:
                    selected = "stabilizer"
                else:
                    # Keep reusable symbolic plans for small queries.
                    deferred_stabilizer = True
        if selected is None and method in {"auto", "pauli"}:
            try:
                if not unitary:
                    raise ResourceError("Pauli propagation requires a unitary circuit.")
                numerator, denominator = budget.as_integer_ratio()
                available_bytes = (numerator << 20) // denominator
                nodes = min(max_work, 100_000, available_bytes // 1024)
                term_limit = min(
                    max_pauli_terms,
                    available_bytes // (2 * (512 + 2 * ((circuit.num_qubits + 7) // 8))),
                )
                if nodes < 2 or term_limit < 1:
                    raise ResourceError("Pauli graph/frontier bookkeeping exceeds the budget.")
                pauli = PauliPlan(
                    circuit,
                    observables,
                    max_terms=term_limit,
                    max_nodes=nodes,
                    max_work=max_work,
                    max_operations=max_operations,
                    max_memory_mb=budget,
                )
                selected = "pauli"
                candidates.append(
                    ExecutionCandidate(
                        "pauli", True, "Bounded exact symbolic Pauli propagation completed."
                    )
                )
            except (ConversionError, ResourceError) as error:
                candidates.append(ExecutionCandidate("pauli", False, str(error)))
        if selected is None and deferred_stabilizer:
            selected = "stabilizer"
        if selected is None and method in {"auto", "mps"}:
            from ._mps import _layout

            mps_profile, reason = (
                _layout(circuit, max_bond_dimension, max_work)
                if unitary and 256 * circuit.num_qubits <= budget * 2**20
                else (None, "MPS requires a unitary circuit and sufficient site workspace.")
            )
            eligible = bool(
                mps_profile
                and mps_profile["analysis_complete"]
                and mps_profile["max_bond"] <= max_bond_dimension
                and mps_profile["workspace_bytes"] <= budget * 2**20
            )
            candidates.append(
                ExecutionCandidate(
                    "mps",
                    eligible,
                    reason
                    if eligible or mps_profile is None
                    else "Exact MPS bond/workspace bound exceeds policy.",
                    None if mps_profile is None else mps_profile["workspace_bytes"],
                )
            )
            if eligible:
                selected = "mps"
        if selected is None and method in {"auto", "components"}:
            from .components import ComponentPlan

            try:
                components = ComponentPlan(
                    circuit,
                    observables,
                    max_qubits=max_qubits,
                    max_memory_mb=budget,
                    max_branches=max_branches,
                    max_work=max_work,
                    max_operations=max_operations,
                )
                useful = (
                    len(components.components) != 1
                    or len(components.components[0][0]) < circuit.num_qubits
                )
                eligible = method == "components" or useful
                candidates.append(
                    ExecutionCandidate(
                        "components",
                        eligible,
                        "Independent quantum/classical factors fit the memory budget."
                        if eligible
                        else "No smaller dependency factor; prefer the unfactored executor.",
                        components.working_bytes,
                    )
                )
                if eligible:
                    selected = "components"
            except ResourceError as error:
                candidates.append(ExecutionCandidate("components", False, str(error)))
        if selected is None and method in {"auto", "tensor-network"} and unitary:
            from ..compute._contraction import TensorNetworkPlan

            try:
                tensor = TensorNetworkPlan(
                    circuit,
                    observables,
                    max_memory_mb=budget,
                    max_work=max_work,
                    max_operations=max_operations,
                )
                dense_size = _dense_bytes(circuit.num_qubits)
                preferred = (
                    method == "tensor-network"
                    or dense_size is None
                    or tensor.working_bytes < dense_size
                )
                if preferred:
                    selected = "tensor-network"
                candidates.append(
                    ExecutionCandidate(
                        "tensor-network",
                        preferred,
                        "An exact contraction path fits the slicing and memory budgets."
                        if preferred
                        else "A path fits, but the dense working model is smaller.",
                        tensor.working_bytes,
                    )
                )
            except ResourceError as error:
                candidates.append(ExecutionCandidate("tensor-network", False, str(error)))
        if selected is None and method in {"auto", "statevector", "density"}:
            density = not unitary or method == "density"
            chosen = "density" if density else "statevector"
            fits = _fits((2 if density else 1) * circuit.num_qubits + 6, budget)
            working_bytes = _dense_bytes(circuit.num_qubits, density)
            reason = (
                "Four-buffer dense working model fits the memory budget."
                if fits
                else "Four-buffer dense working model exceeds the memory budget."
            )
            if fits and density and not circuit.has_runtime_control:
                try:
                    records = plan_density(circuit, max_branches=max_branches)
                    from .density import _resource_check

                    if working_bytes is not None:
                        working_bytes *= records.peak_branches
                    _resource_check(circuit, max_qubits, budget, branches=records.peak_branches)
                except (ResourceError, ConversionError) as error:
                    fits, reason = False, str(error)
            candidates.append(
                ExecutionCandidate(
                    chosen,
                    fits,
                    reason,
                    working_bytes,
                )
            )
            if fits:
                selected = chosen
            if not density and device in {"GPU", "auto"}:
                from ..runtime.backends import get_backend
                from ._cuda import _backend_state_itemsize

                cuda = get_backend("gpu")
                device_name = getattr(cuda, "device", None)
                available, free = _gpu_status() if device_name is None else _gpu_status(device_name)
                needed = _dense_bytes(circuit.num_qubits, itemsize=_backend_state_itemsize(cuda))
                gpu_ok = (
                    available and needed is not None and needed <= min(free // 2, budget * 2**20)
                )
                candidates.append(
                    ExecutionCandidate(
                        "statevector-gpu",
                        gpu_ok,
                        "CUDA state buffers fit the requested and device budgets."
                        if gpu_ok
                        else "CUDA unavailable or insufficient free device memory.",
                        needed,
                    )
                )
                if gpu_ok:
                    selected = "statevector-gpu"
                elif device == "GPU":
                    selected = None
        if selected == "stabilizer":
            from ._stabilizer import readouts

            stabilizer_values = readouts(circuit, observables)
        elif selected == "mps":
            from ._mps import MPSBackend

            runner = MPSBackend(
                max_bond_dimension=max_bond_dimension,
                max_operations=max_operations,
                max_work=max_work,
            )
    return AdaptivePlan(
        circuit,
        observables,
        selected,
        budget,
        policy,
        max_qubits,
        max_branches,
        tuple(candidates),
        mps_profile,
        pauli,
        runner,
        device,
        components,
        tensor,
        stabilizer_values,
    )


@dataclass(frozen=True)
class AdaptiveBackend:
    """Numeric adaptive readouts through backend='auto'; no hidden approximation."""

    name: str = "auto"
    capabilities: BackendCapabilities = BackendCapabilities(
        native_expectations=True,
        sparse_observables=True,
        native_sampling=True,
        density_matrix=True,
        channels=True,
        reset=True,
        classical_control=True,
        runtime_loops=True,
        runtime_index_checks=True,
        mid_circuit_measurements=True,
        measurement_expectations=True,
        deterministic_expectations=True,
        exact_expectations=True,
    )
    _cache: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        from ..interop._parameter_batches import CircuitCache

        object.__setattr__(self, "_cache", CircuitCache(16))

    def expectations_batch(self, circuits, observables, *, options):
        from ..interop._parameter_batches import parameter_batches
        from ..ir.core import UNITARY_GATES
        from ..runtime.backends import _LocalBackend, get_backend

        options = replace(options, max_memory_mb=memory_budget(options.max_memory_mb))
        output = np.empty((len(circuits), len(observables)))
        numpy_dev = get_backend("numpy")
        can_dense_fast = (
            type(numpy_dev) is _LocalBackend and numpy_dev.capabilities.gates == UNITARY_GATES
        )
        for rows, prototype, bindings in parameter_batches(circuits, options.max_memory_mb):
            key = (
                prototype,
                tuple(observables),
                options.max_memory_mb,
                options.max_qubits,
                options.max_branches,
            )
            plan = self._cache.get(
                key,
                lambda prototype=prototype: plan_execution(
                    prototype,
                    observables,
                    max_memory_mb=options.max_memory_mb,
                    max_qubits=options.max_qubits,
                    max_branches=options.max_branches,
                ),
            )
            plan.raise_for_errors()
            if (
                can_dense_fast
                and plan.selected_method in {"statevector", "mps"}
                and not prototype.has_effects
                and prototype.num_qubits <= 16
                and (options.max_qubits is None or prototype.num_qubits <= options.max_qubits)
                and all(op.name in UNITARY_GATES for op in prototype.operations)
            ):
                row_bytes = (
                    64 * (1 << prototype.num_qubits) + 8 * len(bindings) + 64 * len(observables)
                )
                budget_bytes = int(options.max_memory_mb * (2**20))
                if row_bytes <= budget_bytes:
                    from .dense import _expectations_from_state, _TensorOps, statevector

                    ops = _TensorOps()
                    chunk = max(1, min(128, budget_bytes // (2 * row_bytes)))
                    for start in range(0, len(rows), chunk):
                        selected = rows[start : start + chunk]
                        parameters = {k: v[start : start + chunk] for k, v in bindings.items()}
                        states = statevector(
                            prototype,
                            parameters,
                            backend="numpy",
                            batch_shape=(len(selected),),
                            max_qubits=options.max_qubits,
                            max_memory_mb=options.max_memory_mb,
                        )
                        output[list(selected)] = _expectations_from_state(
                            states, observables, prototype.num_qubits, ops
                        )
                    continue
            if plan.selected_method == "stabilizer":
                output[list(rows)] = plan._stabilizer_values
            elif plan.selected_method in {
                "pauli",
                "components",
                "density",
                "statevector",
                "tensor-network",
            }:
                # Bound each chunk by the representation's per-row admission
                # model; avoid retaining a full trajectory's quantum states.
                representation = {
                    "pauli": plan._pauli,
                    "tensor-network": plan._tensor,
                    "components": plan._components,
                }.get(plan.selected_method)
                if representation is not None:
                    per_row = getattr(representation, "working_bytes", None)
                    if per_row is None:
                        per_row = 8 * (len(representation._nodes) + 8)
                else:
                    per_row = next(
                        c.working_bytes
                        for c in plan.candidates
                        if c.method == plan.selected_method and c.eligible
                    )
                chunk = 1
                if per_row is not None:
                    per_row += 8 * len(bindings) + 64 * len(observables)
                    if not prototype.has_runtime_control:
                        chunk = max(
                            1, int(memory_budget(options.max_memory_mb) * 2**20) // (2 * per_row)
                        )
                for start in range(0, len(rows), chunk):
                    selected = rows[start : start + chunk]
                    parameters = {k: v[start : start + chunk] for k, v in bindings.items()}
                    if representation is not None:
                        result = representation.evaluate(parameters, batch_shape=(len(selected),))
                    else:
                        result = plan.evaluate(parameters, batch_shape=(len(selected),))
                    output[list(selected)] = result
            else:
                # The MPS provider owns its numeric batching contract.
                from .batch import expectations_batch

                output[list(rows)] = expectations_batch(
                    [circuits[i] for i in rows],
                    plan.observables,
                    backend=plan._runner,
                    **options.__dict__,
                )
        return output

    def run(self, circuit, *, options):
        from .dense import statevector

        # A full-state request necessarily has exponential output size. It
        # cannot inherit the capacity of a structured readout representation.
        return statevector(
            circuit,
            backend="numpy",
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
        )

    def run_density(self, circuit, *, options):
        from .density import density_matrix

        return density_matrix(
            circuit,
            backend="numpy",
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        )

    def sample_batch(self, circuits, shots, *, options):
        from .dense import sample

        return [
            sample(
                c,
                shots,
                backend="numpy",
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
                seed=None if options.seed is None else options.seed + i,
            )
            for i, c in enumerate(circuits)
        ]
