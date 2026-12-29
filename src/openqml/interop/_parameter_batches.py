"""Group readout workloads by structure while keeping stochastic rows distinct."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ..compute._cache import SingleFlightCache
from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError
from ..ir._traversal import run_frames
from ..ir.core import UNITARY_GATES, integer
from ..ir.parameters import Expression, Parameter, expression


class _Bindings(Mapping):
    """Column views backed by one contiguous row-major parameter matrix."""

    def __init__(self, names, values):
        self.matrix = values
        self._columns = {name: values[:, i] for i, name in enumerate(names)}

    def __getitem__(self, name):
        return self._columns[name]

    def __iter__(self):
        return iter(self._columns)

    def __len__(self):
        return len(self._columns)


def binding_matrix(bindings, names=None, *, rows=0):
    """Reuse the packed buffer when a native engine uses canonical control order."""
    names = tuple(bindings) if names is None else tuple(names)
    if isinstance(bindings, _Bindings) and names == tuple(bindings):
        return bindings.matrix
    if not names:
        return np.empty((integer(rows, "rows"), 0), dtype=float)
    missing = [name for name in names if name not in bindings]
    if missing:
        raise ValidationError(f"Missing parameter bindings: {missing}.")
    columns = []
    for name in names:
        raw_col = np.asarray(bindings[name])
        if raw_col.dtype.kind not in "iuf":
            raise ValidationError("Parameter binding values must be real numeric arrays.")
        try:
            columns.append(np.asarray(raw_col, dtype=float))
        except (TypeError, ValueError) as exc:
            raise ValidationError("Parameter binding values must be real numeric arrays.") from exc
    if any(col.ndim != 1 for col in columns) or len({col.shape[0] for col in columns}) != 1:
        raise ValidationError("Parameter binding columns must be 1D arrays of equal length.")
    matrix = np.stack(columns, axis=-1)
    if not np.isfinite(matrix).all():
        raise ValidationError("Parameter binding values must be finite.")
    return matrix


def _events(circuit):
    """Preorder stream of blocks and operations; no nested path materialization."""
    stack = [iter(((True, circuit),))]
    while stack:
        event = next(stack[-1], None)
        if event is None:
            stack.pop()
            continue
        body, item = event
        yield event
        if body:
            stack.append((False, op) for op in item.operations)
        elif item.blocks:
            stack.append((True, block) for block in item.blocks)


def _signature(circuit, preserve_phase):
    parts = []
    for body, item in _events(circuit):
        if body:
            parts.append(
                (
                    "body",
                    item.num_qubits,
                    item.num_clbits,
                    len(item.operations),
                    item.global_phase if parts and preserve_phase else None,
                )
            )
        else:
            parts.append(
                (
                    "op",
                    item.name,
                    item.qubits,
                    item.clbits,
                    item.matrix,
                    item.kraus,
                    item.condition,
                    len(item.blocks),
                    len(item.params) if item.name in UNITARY_GATES else item.params,
                )
            )
    return tuple(parts)


def _operations(circuit):
    return (item for body, item in _events(circuit) if not body)


def parameter_batches(circuits, max_memory_mb=None, *, preserve_phase=False):
    """Yield (original rows, symbolic prototype, occurrence-value arrays).

    Rotation occurrences, rather than source expressions, become independent
    controls. Fixed matrices, Kraus operators and channel probabilities stay in
    the structure key. Statevector callers retain the phase in a separate column.
    """
    circuits = tuple(circuits)
    budget = memory_budget(max_memory_mb) * 2**20
    groups = {}
    for row, circuit in enumerate(circuits):
        if circuit.parameters:
            raise ValidationError("Parameter batches require fully bound circuits.")
        groups.setdefault(_signature(circuit, preserve_phase), []).append(row)
    for rows in groups.values():
        first = circuits[rows[0]]
        names = tuple(
            f"_oq_{i:08d}_{j:04d}"
            for i, op in enumerate(_operations(first))
            if op.name in UNITARY_GATES
            for j in range(len(op.params))
        )
        phase = preserve_phase and any(circuits[row].global_phase.constant for row in rows)
        columns = len(names) + int(phase)
        if 8 * len(rows) * columns > budget:
            raise ResourceError("Batched parameter values exceed max_memory_mb.")
        values = np.empty((len(rows), columns), dtype=float)
        for row, original in enumerate(rows):
            column = 0
            for op in _operations(circuits[original]):
                if op.name in UNITARY_GATES:
                    for parameter in op.params:
                        values[row, column] = parameter.constant
                        column += 1
        occurrences = iter(names)
        if phase:
            names += ("_oq_phase",)
            values[:, -1] = [circuits[row].global_phase.constant for row in rows]

        def prepare(block, global_phase, occurrences=occurrences):
            operations = []
            for op in block.operations:
                if op.name in UNITARY_GATES and op.params:
                    op = replace(
                        op,
                        params=tuple(expression(Parameter(next(occurrences))) for _ in op.params),
                    )
                if op.blocks:
                    children = []
                    for child in op.blocks:
                        children.append(
                            (yield (child, child.global_phase if preserve_phase else None))
                        )
                    op = replace(op, blocks=tuple(children))
                operations.append(op)
            return replace(
                block,
                global_phase=Expression() if global_phase is None else global_phase,
                operations=tuple(operations),
            )

        phase_expression = expression(Parameter("_oq_phase")) if phase else Expression()
        yield tuple(rows), run_frames(prepare, first, phase_expression), _Bindings(names, values)


class CircuitCache:
    """Instance-local SDK topology cache with per-key compilation admission."""

    def __init__(self, size):
        self.size = integer(size, "cache_size")
        self._cache = SingleFlightCache(self.size)

    def get(self, key, compile_circuit):
        return self._cache.get(key, compile_circuit)

    def clear(self):
        self._cache.clear()
