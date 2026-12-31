"""Batched numeric execution, with native engine dispatch and vectorized NumPy fallback."""

from dataclasses import replace

import numpy as np

from ..compute.kernel import compute_operation, get_compute_kernel, memory_budget
from ..errors import BackendError, ResourceError, ValidationError, _as_tuple, _require_mapping
from ..ir.core import Circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ..ir.parameters import Parameter
from ..runtime.backends import ExecutionOptions, get_backend


def _bound(circuits, bindings):
    rows = None if bindings is None else _as_tuple(bindings, "batch bindings")
    if rows is not None:
        for index, row in enumerate(rows):
            _require_mapping(row, f"bindings[{index}]")
    if isinstance(circuits, Circuit):
        rows = [{}] if rows is None else rows
        return [circuits.bind(row) for row in rows]
    values = _as_tuple(circuits, "circuits")
    if any(not isinstance(c, Circuit) for c in values):
        raise ValidationError("Circuit batches must contain Circuit objects.")
    rows = [{} for _ in values] if rows is None else rows
    if len(values) != len(rows):
        raise ValidationError("Circuit/binding batch lengths differ.")
    return [c.bind(row) for c, row in zip(values, rows, strict=True)]


def _limits(circuits, device, max_qubits):
    for circuit in circuits:
        limit = device.capabilities.max_qubits
        if (limit is not None and circuit.num_qubits > limit) or (
            max_qubits is not None and circuit.num_qubits > max_qubits
        ):
            raise ResourceError(f"Circuit exceeds backend/requested qubit limit for {device.name}.")


def _vectorized_states(circuits, options, *, backend="numpy", like=None):
    from ..ir.parameters import expression
    from .dense import statevector

    first = circuits[0]

    def signature(c):
        return (
            c.num_qubits,
            tuple(
                (op.name, op.qubits, op.clbits, op.matrix, len(op.params)) for op in c.operations
            ),
        )

    if any(signature(c) != signature(first) for c in circuits[1:]):
        return [
            statevector(
                c,
                backend=backend,
                like=like,
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
            )
            for c in circuits
        ]
    operations, bindings = [], {}
    for i, op in enumerate(first.operations):
        params = []
        for j in range(len(op.params)):
            name = f"_batch_{i}_{j}"
            params.append(expression(Parameter(name)))
            bindings[name] = np.array([c.operations[i].params[j].constant for c in circuits])
        operations.append(replace(op, params=tuple(params)) if params else op)
    phase_name = "_batch_global_phase"
    bindings[phase_name] = np.array([c.global_phase.constant for c in circuits])
    prototype = replace(
        first, operations=tuple(operations), global_phase=expression(Parameter(phase_name))
    )
    return statevector(
        prototype,
        bindings,
        backend=backend,
        like=like,
        max_qubits=options.max_qubits,
        max_memory_mb=options.max_memory_mb,
    )


def _observables(observables, circuits, *, max_items=None, allow_sparse=False):
    if isinstance(
        observables, (str, PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
    ):
        observables = (observables,)
    observables = tuple(
        PauliString(item) if isinstance(item, str) else item
        for item in _as_tuple(observables, "observables", max_items=max_items)
    )
    if not observables:
        raise ValidationError("At least one observable is required.")
    for observable in observables:
        for term in _pauli_terms(observable):
            if isinstance(term, PauliString):
                width = len(term.paulis)
            elif allow_sparse and isinstance(term, SparsePauliString):
                width = term.num_qubits
            else:
                expected = "Pauli or Hamiltonian" if allow_sparse else "PauliString or Hamiltonian"
                raise ValidationError(f"Expected {expected} observables.")
            if any(width != c.num_qubits for c in circuits):
                raise ValidationError("Observable width differs from the circuit width.")
    return observables


def _vectorized_densities(circuits, options):
    from ..ir.parameters import expression
    from .density import density_matrix

    first = circuits[0]

    def signature(c):
        return (
            c.num_qubits,
            c.num_clbits,
            tuple(
                (
                    path,
                    op.name,
                    op.qubits,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    op.params if op.name == "classical_set" else len(op.params),
                )
                for path, op in c.walk_operations()
            ),
        )

    if any(signature(c) != signature(first) for c in circuits[1:]):
        return [
            density_matrix(
                c,
                backend="numpy",
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
            )
            for c in circuits
        ]
    prototype, bindings = first, {}
    for index, (path, op) in enumerate(first.walk_operations()):
        if op.name == "classical_set":
            continue
        params = []
        for j in range(len(op.params)):
            name = f"_density_{index}_{j}"
            params.append(expression(Parameter(name)))
            bindings[name] = np.array([c.operation_at(path).params[j].constant for c in circuits])
        if params:
            prototype = prototype.replace_operation(path, replace(op, params=tuple(params)))
    return density_matrix(
        prototype,
        bindings,
        backend="numpy",
        batch_shape=(len(circuits),),
        max_qubits=options.max_qubits,
        max_memory_mb=options.max_memory_mb,
        max_branches=options.max_branches,
    )


def _dense_densities(circuits, device, options):
    from .density import _planning_limit, _resource_check, density_matrix
    from .planning import plan_density

    peak = 1
    for c in circuits:
        branches = (
            plan_density(
                c,
                max_branches=_planning_limit(
                    c,
                    options.max_qubits,
                    options.max_memory_mb,
                    max_branches=options.max_branches,
                ),
            ).peak_branches
            if device is get_backend("numpy") and not c.has_runtime_control
            else 1
        )
        _resource_check(c, options.max_qubits, options.max_memory_mb, branches=branches)
        peak = max(peak, branches)
    width = max(c.num_qubits for c in circuits)
    chunk = max(
        1, min(128, int(memory_budget(options.max_memory_mb) * 2**20 / (64 * 4**width * peak)))
    )

    def evolve_group(group):
        if device is get_backend("numpy"):
            try:
                states = _vectorized_densities(group, options)
            except ResourceError:
                if len(group) == 1:
                    raise
                states = None
            if states is None:
                # Runtime branch workspaces can exceed the static peak estimate.
                middle = len(group) // 2
                yield from evolve_group(group[:middle])
                yield from evolve_group(group[middle:])
                return
        else:
            states = [
                density_matrix(
                    c,
                    backend=device,
                    max_qubits=options.max_qubits,
                    max_memory_mb=options.max_memory_mb,
                    max_branches=options.max_branches,
                )
                for c in group
            ]
        yield group, states

    for start in range(0, len(circuits), chunk):
        yield from evolve_group(circuits[start : start + chunk])


def _lower(circuits, device):
    from ..ir.compiler import decompose

    return [
        decompose(
            replace(c, operations=tuple(op for op in c.operations if op.name != "barrier")),
            basis=device.capabilities.gates,
        )
        for c in circuits
    ]


def _dense_states(circuits, device, options):
    from ..runtime._validation import invoke, validate_states
    from ._cuda import _backend_state_itemsize
    from .dense import _dense_capacity, _resource_check

    itemsize = _backend_state_itemsize(device)
    for circuit in circuits:
        _resource_check(circuit, options.max_qubits, options.max_memory_mb, itemsize=itemsize)
    width = max(c.num_qubits for c in circuits)
    # Bound working buffers independently of the number of retained output states.
    budget = get_compute_kernel()._prepare_budget(options.max_memory_mb)
    chunk = min(128, _dense_capacity(width, budget, itemsize))
    for start in range(0, len(circuits), chunk):
        group = circuits[start : start + chunk]
        if device is get_backend("numpy"):
            states = _vectorized_states(group, options)
        elif callable(getattr(device, "run_batch", None)):
            states = invoke(device, "run_batch", group, options=options)
        else:
            states = [invoke(device, "run", c, options=options) for c in group]
        yield group, validate_states(states, group)


@compute_operation
def expectations_batch(
    circuits,
    observables,
    bindings=None,
    *,
    backend="auto",
    max_qubits=None,
    max_memory_mb=None,
    seed=None,
    max_branches=None,
):
    from ..runtime._validation import invoke, validate_expectations
    from .dense import _expectations_from_state, _TensorOps

    options = ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches)
    max_branches = options.max_branches
    max_memory_mb = options.max_memory_mb
    if isinstance(circuits, Circuit) and not circuits.has_effects:
        is_numpy = isinstance(backend, str) and backend == "numpy"
        from ..runtime import backends as _rt_backends
        from ..runtime.scheduler import _RUNTIME_CONTEXT

        has_hw_candidate = any(
            getattr(b, "capabilities", None) is not None
            and b.capabilities.device_type in {"QPU", "GPU"}
            and getattr(b, "is_available", lambda: True)()
            for b in _rt_backends._REGISTRY.values()
        )
        is_default_auto = (
            _RUNTIME_CONTEXT.get() is None
            and not has_hw_candidate
            and (
                (isinstance(backend, str) and backend == "auto")
                or (not isinstance(backend, str) and backend is get_backend("auto"))
            )
        )
        if is_numpy or (
            is_default_auto
            and (options.max_qubits is None or circuits.num_qubits <= options.max_qubits)
        ):
            from ..ir.core import UNITARY_GATES
            from ..runtime.backends import _LocalBackend
            from ._parameter_batch import numpy_expectations

            device = get_backend("numpy")
            if (
                type(device) is _LocalBackend
                and device.capabilities.gates == UNITARY_GATES
                and (is_numpy or all(op.name in UNITARY_GATES for op in circuits.operations))
            ):
                # Automatic batching must respect the representation selected
                # by the same planner as scalar execution. Materialize readouts
                # once so a generator remains available if the plan is structured.
                dense_route = is_numpy
                if not is_numpy:
                    from .adaptive import plan_execution

                    observables = _observables(observables, (circuits,), allow_sparse=True)
                    plan = plan_execution(
                        circuits,
                        observables,
                        max_qubits=options.max_qubits,
                        max_memory_mb=options.max_memory_mb,
                        max_branches=options.max_branches,
                    )
                    dense_route = plan.selected_method == "statevector"
                if dense_route:
                    output = numpy_expectations(circuits, observables, bindings, options, device)
                    if output is not None:
                        return output
    values = _bound(circuits, bindings)
    sources = (circuits,) if not values and isinstance(circuits, Circuit) else values
    observables = _observables(observables, sources, allow_sparse=True)
    tensor = isinstance(backend, str) and backend in {"torch", "jax"}
    device = None if tensor else get_backend(backend)
    if not values:
        if not tensor:
            _limits(sources, device, options.max_qubits)
        elif (
            sources
            and options.max_qubits is not None
            and sources[0].num_qubits > options.max_qubits
        ):
            raise ResourceError("Circuit exceeds the requested qubit limit.")
        return np.empty((0, len(observables)))
    if not tensor:
        from ..runtime.scheduler import resolve_backend

        device = resolve_backend(device, "expectations", values, observables, options=options)
    if tensor:
        from .dense import expectations

        output = np.asarray(
            [
                np.asarray(
                    expectations(
                        c,
                        observables,
                        backend=backend,
                        max_qubits=max_qubits,
                        max_memory_mb=max_memory_mb,
                        max_branches=max_branches,
                    )
                )
                for c in values
            ]
        )
    else:
        _limits(values, device, max_qubits)
        from ..runtime.backends import check_effects

        for c in values:
            check_effects(c, device, expectation=True)
        values = _lower(values, device)
        if device.capabilities.native_expectations:
            if not device.capabilities.sparse_observables and any(
                isinstance(obs, (SparsePauliString, SparseHamiltonian)) for obs in observables
            ):
                raise ValidationError(f"Backend {device.name!r} requires dense observables.")
            output = invoke(device, "expectations_batch", values, observables, options=options)
        elif any(c.has_effects for c in values) or (
            device.capabilities.density_matrix and not callable(getattr(device, "run", None))
        ):
            from .density import _expectations_from_density

            rows, ops = [], _TensorOps()
            for group, states in _dense_densities(values, device, options):
                stacked = np.stack(states)
                rows.extend(
                    _expectations_from_density(stacked, observables, group[0].num_qubits, ops)
                )
            output = np.asarray(rows)
        else:
            ops, rows = _TensorOps(), []
            for group, states in _dense_states(values, device, options):
                if len({c.num_qubits for c in group}) == 1:
                    stacked = np.stack(states)
                    rows.extend(
                        _expectations_from_state(stacked, observables, group[0].num_qubits, ops)
                    )
                else:
                    rows.extend(
                        [
                            _expectations_from_state(state, observables, c.num_qubits, ops)
                            for c, state in zip(group, states, strict=True)
                        ]
                    )
            output = np.asarray(rows)
    return validate_expectations(
        output,
        len(values),
        observables,
        bounded=tensor or device.capabilities.bounded_expectations,
    )


@compute_operation
def execute_batch(
    circuits,
    bindings=None,
    *,
    backend="auto",
    shots=None,
    seed=None,
    max_qubits=None,
    max_memory_mb=None,
    max_branches=None,
    max_loop_steps=None,
    classical_bits=None,
    like=None,
):
    """Execute numeric parameter rows; Torch/JAX also batch effectful circuits."""
    from ..runtime._validation import (
        invoke,
        project_counts,
        validate_classical_bits,
        validate_shots,
    )
    from ._stabilizer import StabilizerBackend
    from .dense import ExecutionResult, _validate_counts, execute

    options = ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches)
    max_branches = options.max_branches
    max_memory_mb = options.max_memory_mb
    if max_loop_steps is not None:
        max_loop_steps = integer(max_loop_steps, "max_loop_steps", 1)
    if shots is not None:
        shots = validate_shots(shots)
    classical_bits = validate_classical_bits(None, classical_bits)
    if classical_bits is not None and shots is None:
        raise ValidationError("Set shots when selecting classical count bits.")
    tensor = isinstance(backend, str) and backend in {"torch", "jax"}
    if tensor and bindings is not None:
        bindings = _as_tuple(bindings, "batch bindings")
    values = _bound(circuits, bindings)
    if tensor:
        sources = (circuits,) if not values and isinstance(circuits, Circuit) else values
        for c in sources:
            validate_classical_bits(c, classical_bits)
            if not c.has_effects:
                raise ValidationError("Tensor execute_batch requires effectful circuits.")
            if c.has_measurements and shots is None:
                raise ValidationError("Set shots for a measured circuit.")
            if max_qubits is not None and c.num_qubits > max_qubits:
                raise ResourceError("Circuit exceeds the requested qubit limit.")
        if isinstance(circuits, Circuit):
            from ._absorption import execute_tensor_control_batch

            # _bound already validates every numeric row, including finite values.
            rows = ({},) if bindings is None else bindings
            return execute_tensor_control_batch(
                circuits, rows, backend, options, shots, classical_bits, max_loop_steps, like
            )
        return [
            execute(
                c,
                backend=backend,
                shots=shots,
                seed=None if seed is None else seed + i,
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                max_loop_steps=max_loop_steps,
                classical_bits=classical_bits,
                like=like,
            )
            for i, c in enumerate(values)
        ]
    if like is not None:
        raise ValidationError("like selects the device for Torch or JAX effectful execution.")
    device = get_backend(backend)
    if not values:
        if isinstance(circuits, Circuit):
            _limits((circuits,), device, max_qubits)
            validate_classical_bits(circuits, classical_bits)
        return []
    from ..runtime.scheduler import resolve_backend

    task = (
        "sampling"
        if shots is not None
        else "density"
        if any(c.has_effects for c in values)
        else "statevector"
    )
    device = resolve_backend(device, task, values, options=options, shots=shots)
    from .adaptive import AdaptiveBackend

    if isinstance(device, AdaptiveBackend):
        device = get_backend("numpy")
    for c in values:
        validate_classical_bits(c, classical_bits)
    _limits(values, device, max_qubits)
    from ..runtime.backends import check_effects

    for c in values:
        check_effects(c, device)
    from ._mps import MPSBackend

    if (
        shots is not None
        and device.capabilities.native_sampling
        and not isinstance(device, StabilizerBackend)
        and not (classical_bits is not None and isinstance(device, MPSBackend))
    ):
        if max_loop_steps is not None and any(c.has_runtime_control for c in values):
            raise ValidationError("max_loop_steps applies to local NumPy execution.")
        counts = invoke(device, "sample_batch", _lower(values, device), shots, options=options)
        if not isinstance(counts, (list, tuple)) or len(counts) != len(values):
            raise BackendError("Invalid native sampler batch length.")
        for row, circuit in zip(counts, values, strict=True):
            _validate_counts(row, circuit, shots)
        return [
            ExecutionResult(
                device.name,
                None,
                None,
                project_counts(row, classical_bits),
                classical_bits=classical_bits,
            )
            for row in counts
        ]
    if (
        shots is not None
        or any(c.has_effects for c in values)
        or (
            device.capabilities.density_matrix
            and (
                not callable(getattr(device, "run", None))
                or getattr(device, "method", None) == "density_matrix"
            )
        )
    ):
        return [
            execute(
                c,
                backend=device,
                shots=shots,
                seed=None if seed is None else seed + i,
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                max_loop_steps=max_loop_steps,
                classical_bits=classical_bits,
            )
            for i, c in enumerate(values)
        ]
    values = _lower(values, device)
    results = []
    for _, states in _dense_states(values, device, options):
        results.extend(ExecutionResult(device.name, np.abs(state) ** 2, state) for state in states)
    return results
