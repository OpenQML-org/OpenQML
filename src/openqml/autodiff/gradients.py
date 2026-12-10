"""Prepared, bounded parameter-shift products over portable circuit IR.

Plans compile derivative expressions and backend lowering once. Deterministic
backends can share identical primal points inside a bounded reuse window.
No bound inputs, shifted results or quantum states survive an evaluation.
"""

from dataclasses import dataclass, field, replace
from itertools import islice

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.parameters import Expression, Parameter, expression, real
from ..runtime.backends import ExecutionOptions, get_backend
from ..sim.batch import expectations_batch
from ._common import _binding_columns, _names, _observables, _real_array

_TWO_SHIFTS = ((np.pi / 2, 0.5), (-np.pi / 2, -0.5))
_CONTROL_A = (np.sqrt(2) + 1) / (4 * np.sqrt(2))
_CONTROL_B = (1 - np.sqrt(2)) / (4 * np.sqrt(2))
_CONTROL_SHIFTS = (
    (np.pi / 2, _CONTROL_A),
    (-np.pi / 2, -_CONTROL_A),
    (3 * np.pi / 2, _CONTROL_B),
    (-3 * np.pi / 2, -_CONTROL_B),
)
_PROBABILITY_SHIFTS = ((1.0, 1.0), (0.0, -1.0))
_CONST_EXPR = {0.0: expression(0.0), 1.0: expression(1.0), 0.75: expression(0.75)}


def _is_simple_param(expr):
    return (
        expr.op is None
        and not expr.constant
        and len(expr.terms) == 1
        and expr.terms[0][1] == 1.0
    )


def _coefficient(value, bindings):
    if isinstance(value, Expression):
        if _is_simple_param(value):
            return real(bindings[value.terms[0][0]])
        return real(value.evaluate(bindings))
    return value


def _shift_sampler_seed(backend, options):
    from ..runtime.scheduler import QPUBackend, _ObservedBackend
    from ..sim.measurement import ShotBackend

    while isinstance(backend, (QPUBackend, _ObservedBackend)):
        backend = backend.backend
    if isinstance(backend, ShotBackend):
        return (backend.seed if options["seed"] is None else options["seed"]), True
    if not isinstance(backend, str) and not backend.capabilities.deterministic_expectations:
        return options["seed"], False
    return None, False


def _shift_readouts(jobs, observables, backend, options, seed_spec, offset):
    seed, per_row = seed_spec
    if seed is None:
        return expectations_batch(jobs, observables, backend=backend, **options), 1
    if not per_row:
        stream = np.random.SeedSequence(seed, spawn_key=(offset,))
        seeded = dict(options, seed=int(stream.generate_state(1)[0]))
        return expectations_batch(jobs, observables, backend=backend, **seeded), 1
    # Assign streams by logical evaluation order, independent of chunk size.
    values = []
    for index, job in enumerate(jobs, offset):
        stream = np.random.SeedSequence(seed, spawn_key=(index,))
        seeded = dict(options, seed=int(stream.generate_state(1)[0]))
        values.append(expectations_batch((job,), observables, backend=backend, **seeded)[0])
    return np.stack(values), len(values)


def _recipe(gate, base):
    if gate in {"bit_flip", "phase_flip", "depolarizing"}:
        return _PROBABILITY_SHIFTS, True
    if gate in {"amplitude_damping", "phase_damping"}:
        if base >= 1:
            raise ValidationError("Damping derivatives require an interior probability below 1.")
        scale = 1 / (2 * np.sqrt(1 - base))
        return (
            ((0.0, -scale), (1.0, scale))
            if gate == "phase_damping"
            else ((0.0, -2 + scale), (1.0, -2 + 3 * scale), (0.75, 4 - 4 * scale))
        ), True
    return (_CONTROL_SHIFTS if gate in {"crx", "cry", "crz"} else _TWO_SHIFTS), False


def _is_local_numpy_backend(backend, *, width=None, chunk_size=None, options=None):
    if isinstance(backend, str):
        return backend == "numpy"
    from ..runtime.backends import _LocalBackend
    from ..sim.adaptive import AdaptiveBackend

    if type(backend) is _LocalBackend and backend.name == "numpy":
        return True
    if type(backend) is AdaptiveBackend:
        if width is None or chunk_size is None or options is None:
            return True
        max_qubits = options.get("max_qubits")
        if width > 20 or (max_qubits is not None and width > max_qubits):
            return False
        budget_bytes = options["max_memory_mb"] * (1 << 20)
        return 64 * chunk_size * (1 << width) <= budget_bytes
    return False


def _build_unitary_template(circuit):
    """Build a symbolic-only slot template for fast batched local-NumPy shifts."""
    new_ops = []
    slot_exprs = []
    slot_names = []
    slot_map = {}
    for op_idx, op in enumerate(circuit.operations):
        if not op.params:
            new_ops.append(op)
            continue
        changed = False
        new_params = []
        for p_idx, expr in enumerate(op.params):
            if expr.parameters:
                s_idx = len(slot_exprs)
                s_name = f"__s{s_idx}"
                slot_exprs.append(expr)
                slot_names.append(s_name)
                slot_map[(op_idx, p_idx)] = s_idx
                new_params.append(expression(Parameter(s_name)))
                changed = True
            else:
                new_params.append(expr)
        new_ops.append(replace(op, params=tuple(new_params)) if changed else op)
    template = replace(circuit, operations=tuple(new_ops), global_phase=expression(0.0))
    return template, tuple(slot_names), tuple(slot_exprs), slot_map


@dataclass(frozen=True)
class _Occurrence:
    path: tuple
    parameter_index: int
    gate: str
    derivatives: tuple


@dataclass(frozen=True)
class ShiftPlan:
    """Compile occurrence-wise Jacobians, JVPs and VJPs for a selected backend.

    parameters fixes source column ownership; method overrides select/reorder it.
    Inputs accept binding rows or named scalar/vector columns. max_reuse_rows
    bounds point grouping; chunk_size bounds submitted shifted circuits. Reuse
    requires the backend's deterministic_expectations contract. Shot estimators
    keep independent requests. Rebuild after changing backend configuration,
    lowering, or the registered backend instance.
    """

    circuit: Circuit
    observables: tuple
    parameters: tuple | None = None
    backend: object = "auto"
    max_qubits: int | None = None
    max_memory_mb: float = 256
    max_branches: int = 256
    seed: int | None = None
    coalesce: bool | None = None
    max_reuse_rows: int = 256
    lowered_circuit: Circuit = field(init=False)
    _occurrences: tuple = field(init=False, repr=False)
    _default_occurrences: tuple = field(init=False, repr=False)
    _symbols: tuple = field(init=False, repr=False)
    _lowered_symbols: tuple = field(init=False, repr=False)
    _execution_backend: object = field(init=False, repr=False)
    _pure_unitary: bool = field(init=False, repr=False)
    _check_exprs: tuple = field(init=False, repr=False)
    _unitary_template: object = field(init=False, repr=False)

    def __post_init__(self):
        _require_circuit(self.circuit)
        from ..ir._control import flatten_static_control

        symbols = self.circuit.parameters
        names = _names(self.parameters, symbols)
        obs = _observables(self.observables, self.circuit.num_qubits, label="Shift")
        size = integer(self.max_reuse_rows, "max_reuse_rows", 1)
        ExecutionOptions(self.max_qubits, self.max_memory_mb, self.seed, self.max_branches)
        source = self.circuit
        if source.has_runtime_control and names:
            work = get_compute_kernel()._prepare_budget(self.max_memory_mb).max_bytes // 256
            source = flatten_static_control(source, max_work=min(100_000, work))
        tensor = isinstance(self.backend, str) and self.backend in {"torch", "jax"}
        backend = self.backend if tensor else get_backend(self.backend)
        if not tensor:
            from ..runtime.scheduler import PriorityBackend, resolve_backend

            if isinstance(backend, PriorityBackend):
                from ..runtime.costs import TrainingWorkload
                from ..runtime.scheduler import CostAwareBackend

                work = None
                if isinstance(backend, CostAwareBackend):
                    shifts = TrainingWorkload.parameter_shift(self.circuit, obs, parameters=names)
                    work = replace(
                        backend.workload,
                        gradient_evaluations=max(
                            backend.workload.gradient_evaluations, shifts.gradient_evaluations
                        ),
                    )
                backend = resolve_backend(
                    backend,
                    "expectations",
                    [source],
                    obs,
                    options=ExecutionOptions(
                        self.max_qubits, self.max_memory_mb, self.seed, self.max_branches
                    ),
                    workload=work,
                )
                # A derivative evaluation must keep the provider's lowering,
                # noise placement and determinism contract for all its shifts.
                object.__setattr__(self, "backend", backend)
        exact = tensor or backend.capabilities.deterministic_expectations
        if self.coalesce is not None and type(self.coalesce) is not bool:
            raise ValidationError("coalesce must be a boolean or None.")
        if self.coalesce and not exact:
            raise ValidationError(
                "Job coalescing requires deterministic_expectations=True on the backend."
            )
        prepare = None if tensor else getattr(backend, "prepare_gradient_circuit", None)
        if prepare is not None and not callable(prepare):
            raise ValidationError("prepare_gradient_circuit must be callable.")
        lowered = source if prepare is None else prepare(source)
        if (
            not isinstance(lowered, Circuit)
            or lowered.num_qubits != self.circuit.num_qubits
            or set(lowered.parameters) - set(symbols)
        ):
            raise ValidationError(
                "Backend gradient preparation must preserve wires and parameter names."
            )
        positions = {name: index for index, name in enumerate(names)}
        derivatives, occurrences = {}, []
        loop_blocks = set()
        for path, op in lowered.walk_operations():
            if op.name == "while_loop":
                loop_blocks.add(path + (0,))
            for index, angle in enumerate(op.params):
                selected = angle.parameters & positions.keys()
                if selected and any(path[:i] in loop_blocks for i in range(2, len(path), 2)):
                    raise ValidationError(
                        "Parameter shifts inside runtime loops can shift a gate multiple times. "
                        "Use native Torch/JAX differentiation for feedback loops."
                    )
                partials = []
                for name in sorted(selected, key=positions.__getitem__):
                    key = (id(angle), name)
                    if key not in derivatives:
                        derivative = angle.derivative(name)
                        derivatives[key] = (
                            derivative if derivative.parameters else real(derivative.evaluate({}))
                        )
                    partials.append((positions[name], derivatives[key]))
                if partials:
                    occurrences.append(_Occurrence(path, index, op.name, tuple(partials)))
        occ_tuple = tuple(occurrences)
        default_occ = tuple((o, o.derivatives) for o in occ_tuple)
        pure_unitary = (
            not self.circuit.has_effects
            and not self.circuit.has_runtime_control
            and not lowered.has_effects
            and not lowered.has_runtime_control
        )
        check_exprs = []
        if pure_unitary:
            seen_exprs = set()
            for circ in (self.circuit, lowered) if lowered is not self.circuit else (self.circuit,):
                gp = circ.global_phase
                if not _is_simple_param(gp) and (gp.op is not None or gp.terms):
                    if id(gp) not in seen_exprs:
                        seen_exprs.add(id(gp))
                        check_exprs.append(gp)
                for op in circ.operations:
                    for angle in op.params:
                        if not _is_simple_param(angle) and (angle.op is not None or angle.terms):
                            if id(angle) not in seen_exprs:
                                seen_exprs.add(id(angle))
                                check_exprs.append(angle)
        for name, value in (
            ("parameters", names),
            ("observables", obs),
            ("max_reuse_rows", size),
            ("coalesce", exact if self.coalesce is None else self.coalesce),
            ("lowered_circuit", lowered),
            ("_occurrences", occ_tuple),
            ("_default_occurrences", default_occ),
            ("_symbols", symbols),
            ("_lowered_symbols", lowered.parameters),
            ("_execution_backend", backend),
            ("_pure_unitary", pure_unitary),
            ("_check_exprs", tuple(check_exprs)),
            ("_unitary_template", None),
        ):
            object.__setattr__(self, name, value)

    @property
    def occurrence_count(self):
        return len(self._occurrences)

    @property
    def shift_evaluations(self):
        """Uncoalesced VJP/Jacobian circuit count per input row, excluding primal."""
        return sum(
            4 if o.gate in {"crx", "cry", "crz"} else 3 if o.gate == "amplitude_damping" else 2
            for o in self._occurrences
        )

    def _pack_rows(self, columns, count):
        if not self._symbols:
            return None
        packed = np.empty((count, len(self._symbols)), dtype="<f8")
        for col_idx, name in enumerate(self._symbols):
            packed[:, col_idx] = columns[name]
        return packed

    def _key(self, columns, index):
        # Full float bytes, rather than a digest, distinguish every bound point,
        # including signed zero. These keys exist only within this invocation.
        return np.asarray([columns[name][index] for name in self._symbols], dtype="<f8").tobytes()

    def _bindings(self, bindings, batch_size):
        columns, count = _binding_columns(bindings, self._symbols, batch_size, label="Shift")
        if self._pure_unitary:
            for expr in self._check_exprs:
                expr.evaluate(columns)
            return columns, count
        packed = self._pack_rows(columns, count)
        checked = set()
        for index in range(count):
            key = b"" if packed is None else packed[index].tobytes()
            if key in checked:
                continue
            values = {name: columns[name][index] for name in self._symbols}
            # Scalar IR binding is the authoritative domain check. Preflight
            # all source and lowered rows before submitting any external work.
            self.circuit.bind(values)
            if self.lowered_circuit is not self.circuit:
                self.lowered_circuit.bind({name: values[name] for name in self._lowered_symbols})
            if len(checked) >= self.max_reuse_rows:
                checked.clear()
            checked.add(key)
        return columns, count

    def _selection(self, parameters):
        names = _names(parameters, self.parameters)
        if names == self.parameters:
            return names, self._default_occurrences
        source_positions = {name: index for index, name in enumerate(self.parameters)}
        positions = {source_positions[name]: index for index, name in enumerate(names)}
        occurrences = tuple(
            (
                occurrence,
                tuple((positions[p], expr) for p, expr in occurrence.derivatives if p in positions),
            )
            for occurrence in self._occurrences
            if any(p in positions for p, _ in occurrence.derivatives)
        )
        return names, occurrences

    def _options(self, overrides):
        options = dict(
            max_qubits=self.max_qubits,
            max_memory_mb=self.max_memory_mb,
            max_branches=self.max_branches,
            seed=self.seed,
        )
        if set(overrides) - set(options):
            raise ValidationError("Unknown shift execution option.")
        options.update(overrides)
        ExecutionOptions(**options)
        return options

    def _backend(self):
        if isinstance(self.backend, str) and self.backend not in {"torch", "jax"}:
            if get_backend(self.backend) is not self._execution_backend:
                raise ValidationError(
                    "Registered backend changed; recreate the shift plan or layer."
                )
        if (
            self.coalesce
            and not isinstance(self._execution_backend, str)
            and not self._execution_backend.capabilities.deterministic_expectations
        ):
            raise ValidationError("Backend determinism changed; recreate the shift plan or layer.")
        return self._execution_backend

    def _groups(self, columns, count):
        if not self.coalesce:
            yield from ((index,) for index in range(count))
            return
        packed = self._pack_rows(columns, count)
        for start in range(0, count, self.max_reuse_rows):
            groups = {}
            end = min(count, start + self.max_reuse_rows)
            if packed is None:
                yield tuple(range(start, end))
                continue
            for index in range(start, end):
                groups.setdefault(packed[index].tobytes(), []).append(index)
            yield from (tuple(indices) for indices in groups.values())

    def _tasks(self, columns, count, occurrences, mode, vectors):
        for members in self._groups(columns, count):
            indices = np.asarray(members, dtype=int)
            if mode == "vjp":
                indices = indices[np.any(vectors[indices] != 0, axis=-1)]
            if not indices.size:
                continue
            row0 = indices[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}
            bound = None
            bound_ops = None
            for occurrence, partials in occurrences:
                if mode == "jvp":
                    if len(indices) == 1:
                        row = vectors[row0]
                        direction = sum(
                            _coefficient(expr, values) * row[p]
                            for p, expr in partials
                            if row[p] != 0
                        )
                        if direction == 0:
                            continue
                        recipients, coefficients = indices, (direction,)
                    else:
                        direction = np.zeros(len(indices))
                        for position, expr in partials:
                            selected = vectors[indices, position]
                            if np.any(selected != 0):
                                direction += _coefficient(expr, values) * selected
                        keep = direction != 0
                        recipients, coefficients = indices[keep], direction[keep]
                        if not recipients.size:
                            continue
                else:
                    coefficients = tuple(
                        (position, value)
                        for position, expr in partials
                        if (value := _coefficient(expr, values)) != 0
                    )
                    if not coefficients:
                        continue
                    recipients = indices
                if bound is None:
                    bound = self.lowered_circuit.bind(values)
                    bound_ops = bound.operations
                path = occurrence.path
                flat = len(path) == 1
                operation = bound_ops[path[0]] if flat else bound.operation_at(path)
                p_idx = occurrence.parameter_index
                base = operation.params[p_idx].constant
                shifts, absolute = _recipe(occurrence.gate, base)
                single_param = len(operation.params) == 1
                for shift, weight in shifts:
                    val = shift if absolute else base + shift
                    expr = _CONST_EXPR.get(val) if absolute else None
                    if expr is None:
                        expr = expression(val)
                    if single_param:
                        new_op = replace(operation, params=(expr,))
                    else:
                        params = list(operation.params)
                        params[p_idx] = expr
                        new_op = replace(operation, params=tuple(params))
                    if flat:
                        op_pos = path[0]
                        job = replace(
                            bound,
                            operations=bound_ops[:op_pos] + (new_op,) + bound_ops[op_pos + 1 :],
                        )
                    else:
                        job = bound.replace_operation(path, new_op)
                    yield recipients, coefficients, weight, job

    def _get_unitary_template(self):
        tpl = self._unitary_template
        if tpl is None:
            tpl = _build_unitary_template(self.lowered_circuit)
            object.__setattr__(self, "_unitary_template", tpl)
        return tpl

    def _unitary_shift_tasks(self, columns, count, occurrences, mode, vectors, slot_exprs, slot_map):
        for members in self._groups(columns, count):
            indices = np.asarray(members, dtype=int)
            if mode == "vjp":
                indices = indices[np.any(vectors[indices] != 0, axis=-1)]
            if not indices.size:
                continue
            row0 = indices[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}
            base_angles = None
            for occurrence, partials in occurrences:
                if mode == "jvp":
                    if len(indices) == 1:
                        row = vectors[row0]
                        direction = sum(
                            _coefficient(expr, values) * row[p]
                            for p, expr in partials
                            if row[p] != 0
                        )
                        if direction == 0:
                            continue
                        recipients, coefficients = indices, (direction,)
                    else:
                        direction = np.zeros(len(indices))
                        for position, expr in partials:
                            selected = vectors[indices, position]
                            if np.any(selected != 0):
                                direction += _coefficient(expr, values) * selected
                        keep = direction != 0
                        recipients, coefficients = indices[keep], direction[keep]
                        if not recipients.size:
                            continue
                else:
                    coefficients = tuple(
                        (position, value)
                        for position, expr in partials
                        if (value := _coefficient(expr, values)) != 0
                    )
                    if not coefficients:
                        continue
                    recipients = indices
                if base_angles is None:
                    base_angles = np.array(
                        [
                            float(
                                values[expr.terms[0][0]]
                                if _is_simple_param(expr)
                                else expr.evaluate(values)
                            )
                            for expr in slot_exprs
                        ],
                        dtype=np.float64,
                    )
                slot_idx = slot_map[(occurrence.path[0], occurrence.parameter_index)]
                base = base_angles[slot_idx]
                shifts, absolute = _recipe(occurrence.gate, base)
                for shift, weight in shifts:
                    shifted_val = shift if absolute else base + shift
                    yield recipients, coefficients, weight, base_angles, slot_idx, shifted_val

    def _accumulate_chunk(self, values, group, mode, vectors, result, kernel):
        for value, entry in zip(values, group, strict=True):
            rows, coefficients, weight = entry[0], entry[1], entry[2]
            delta = weight * value
            if len(rows) == 1:
                row = rows[0]
                if mode == "jvp":
                    result[row] += coefficients[0] * delta
                else:
                    product = (
                        float(kernel.matmul(vectors[row], delta))
                        if mode == "vjp"
                        else delta
                    )
                    for position, coefficient in coefficients:
                        if mode == "vjp":
                            result[row, position] += coefficient * product
                        else:
                            result[row, :, position] += coefficient * product
            elif mode == "jvp":
                result[rows] += coefficients[:, None] * delta
            else:
                product = (
                    kernel.matmul(vectors[rows], delta)
                    if mode == "vjp"
                    else delta
                )
                for position, coefficient in coefficients:
                    if mode == "vjp":
                        result[rows, position] += coefficient * product
                    else:
                        result[rows, :, position] += coefficient * product

    def _evaluate(self, columns, count, occurrences, mode, vectors, result, chunk_size, options):
        size = integer(chunk_size, "chunk_size", 2)
        options = self._options(options)
        backend = self._backend()
        seed = _shift_sampler_seed(backend, options)
        kernel = get_compute_kernel()
        if (
            seed[0] is None
            and self._pure_unitary
            and _is_local_numpy_backend(
                backend,
                width=self.lowered_circuit.num_qubits,
                chunk_size=size,
                options=options,
            )
            and all(len(o.path) == 1 for o, _ in occurrences)
        ):
            from ..sim.dense import _expectations_from_state, _TensorOps, statevector

            template, slot_names, slot_exprs, slot_map = self._get_unitary_template()
            n_slots = len(slot_names)
            ops = _TensorOps("numpy")
            tasks = iter(
                self._unitary_shift_tasks(
                    columns, count, occurrences, mode, vectors, slot_exprs, slot_map
                )
            )
            while group := list(islice(tasks, size)):
                m = len(group)
                angle_matrix = np.empty((m, n_slots), dtype=np.float64)
                for j, (_, _, _, base_angles, slot_idx, shifted_val) in enumerate(group):
                    angle_matrix[j] = base_angles
                    angle_matrix[j, slot_idx] = shifted_val
                chunk_bindings = {slot_names[k]: angle_matrix[:, k] for k in range(n_slots)}
                states = statevector(
                    template,
                    chunk_bindings,
                    backend="numpy",
                    max_qubits=options["max_qubits"],
                    max_memory_mb=options["max_memory_mb"],
                )
                values = _expectations_from_state(states, self.observables, template.num_qubits, ops)
                self._accumulate_chunk(values, group, mode, vectors, result, kernel)
            if not np.isfinite(result).all():
                raise ValidationError("Shift derivatives exceed finite real precision.")
            return result

        offset = 0
        tasks = iter(self._tasks(columns, count, occurrences, mode, vectors))
        while group := list(islice(tasks, size)):
            values, _ = _shift_readouts(
                [task[3] for task in group], self.observables, backend, options, seed, offset
            )
            offset += len(group)
            self._accumulate_chunk(values, group, mode, vectors, result, kernel)
        if not np.isfinite(result).all():
            raise ValidationError("Shift derivatives exceed finite real precision.")
        return result

    def jacobian(self, bindings, *, parameters=None, chunk_size=64, batch_size=None, **options):
        """Return the explicitly requested (batch, readouts, parameters) Jacobian."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        result = np.zeros((count, len(self.observables), len(names)))
        return self._evaluate(
            columns, count, occurrences, "jacobian", None, result, chunk_size, options
        )

    def linearize(self, bindings, *, parameters=None, chunk_size=64, batch_size=None, **options):
        """Evaluate primal and a bounded explicit Jacobian in shared submission batches.

        This opts into O(batch*readouts*parameters) storage to avoid a second
        provider round trip when loss cotangents become available. A whole
        stencil is one submission only when it fits chunk_size/provider limits.
        """
        from ._linearization import linearize

        return linearize(
            self,
            bindings,
            parameters=parameters,
            chunk_size=chunk_size,
            batch_size=batch_size,
            **options,
        )

    def vjp(
        self, bindings, cotangents, *, parameters=None, chunk_size=64, batch_size=None, **options
    ):
        """Stream (batch, parameters) contractions without a dense Jacobian."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        vectors = _real_array(cotangents, (count, len(self.observables)), "Cotangents")
        result = np.zeros((count, len(names)))
        return self._evaluate(
            columns, count, occurrences, "vjp", vectors, result, chunk_size, options
        )

    def jvp(
        self, bindings, tangents, *, parameters=None, chunk_size=64, batch_size=None, **options
    ):
        """Stream (batch, readouts) directions; cancelled occurrences submit no jobs."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        vectors = _real_array(tangents, (count, len(names)), "Tangents")
        result = np.zeros((count, len(self.observables)))
        return self._evaluate(
            columns, count, occurrences, "jvp", vectors, result, chunk_size, options
        )


def _wrapper_plan(circuit, observables, parameters, backend, options):
    constructor = {
        key: options.pop(key)
        for key in (
            "coalesce",
            "max_reuse_rows",
            "max_qubits",
            "max_memory_mb",
            "max_branches",
            "seed",
        )
        if key in options
    }
    return ShiftPlan(circuit, observables, parameters, backend, **constructor)


def parameter_shift_jacobian(
    circuit,
    observables,
    bindings_batch,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return a (batch, readouts, parameters) Jacobian in source parameter order."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).jacobian(
        bindings_batch, chunk_size=chunk_size, **options
    )


def parameter_shift_vjp(
    circuit,
    observables,
    bindings_batch,
    cotangents,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return streamed (batch, parameters) cotangent contractions."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).vjp(
        bindings_batch, cotangents, chunk_size=chunk_size, **options
    )


def parameter_shift_jvp(
    circuit,
    observables,
    bindings_batch,
    tangents,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return streamed (batch, readouts) directional derivatives."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).jvp(
        bindings_batch, tangents, chunk_size=chunk_size, **options
    )


def parameter_shift(circuit, observable, bindings, **options):
    names = _names(options.get("parameters"), _require_circuit(circuit).parameters)
    options["parameters"] = names
    jacobian = parameter_shift_jacobian(circuit, (observable,), (bindings,), **options)[0, 0]
    return dict(zip(names, jacobian.tolist(), strict=True))
