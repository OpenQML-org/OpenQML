"""Bounded local-matrix and diagonal fusion plans for statevector evolution."""

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ..compute.kernel import _torch_compiling, get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir.core import UNITARY_GATES

_NUMPY_OPS_CACHE = None
_NUMPY_OPS_LOCK = threading.Lock()


def _numpy_ops():
    global _NUMPY_OPS_CACHE
    if _NUMPY_OPS_CACHE is None:
        with _NUMPY_OPS_LOCK:
            if _NUMPY_OPS_CACHE is None:
                from .dense import _TensorOps

                _NUMPY_OPS_CACHE = _TensorOps("numpy")
    return _NUMPY_OPS_CACHE


@lru_cache(maxsize=512)
def _fixed_values_to_numpy(values: tuple) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.complex128)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, slots=True)
class FixedMatrix:
    """Immutable constant local unitary backed by raw bytes for zero-copy NumPy views."""

    _values: tuple | None = None
    _raw: bytes = b""
    _shape: tuple[int, ...] = ()

    def __post_init__(self):
        if not self._raw and self._values is not None:
            arr = _fixed_values_to_numpy(self._values)
            object.__setattr__(self, "_raw", arr.tobytes())
            object.__setattr__(self, "_shape", arr.shape)

    @property
    def values(self) -> tuple:
        vals = self._values
        if vals is None:
            arr = np.frombuffer(self._raw, dtype=np.complex128).reshape(self._shape)
            vals = tuple(tuple(complex(v) for v in row) for row in arr.tolist())
            object.__setattr__(self, "_values", vals)
        return vals

    def as_numpy(self) -> np.ndarray:
        return np.frombuffer(self._raw, dtype=np.complex128).reshape(self._shape)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, FixedMatrix):
            return NotImplemented
        return self._shape == other._shape and self._raw == other._raw

    def __hash__(self) -> int:
        return hash((self._shape, self._raw))

    def __repr__(self) -> str:
        return f"FixedMatrix(values={self.values!r})"


def _fixed_matrix_from_array(matrix: np.ndarray) -> FixedMatrix:
    arr = np.ascontiguousarray(matrix, dtype=np.complex128)
    return FixedMatrix(None, arr.tobytes(), arr.shape)


class GateGroup(NamedTuple):
    qubits: tuple
    operations: tuple
    pieces: tuple
    parameters: tuple


class FusionProgram(NamedTuple):
    # Retain the source, making its identity a safe cache key until eviction.
    source: tuple
    groups: tuple


def embed_numpy(matrix, qubits, target):
    if tuple(qubits) == tuple(target):
        return matrix
    if len(qubits) == 1:
        batch = matrix.shape[:-2]
        out = np.zeros(batch + (4, 4), dtype=matrix.dtype)
        if qubits[0] == target[0]:
            m00 = matrix[..., 0, 0]
            m01 = matrix[..., 0, 1]
            m10 = matrix[..., 1, 0]
            m11 = matrix[..., 1, 1]
            out[..., 0, 0] = m00
            out[..., 1, 1] = m00
            out[..., 0, 2] = m01
            out[..., 1, 3] = m01
            out[..., 2, 0] = m10
            out[..., 3, 1] = m10
            out[..., 2, 2] = m11
            out[..., 3, 3] = m11
        else:
            out[..., :2, :2] = matrix
            out[..., 2:, 2:] = matrix
        return out
    rank = matrix.ndim - 2
    return np.ascontiguousarray(
        matrix.reshape(matrix.shape[:-2] + (2, 2, 2, 2))
        .transpose(tuple(range(rank)) + (rank + 1, rank, rank + 3, rank + 2))
        .reshape(matrix.shape)
    )


def embed_native(matrix, qubits, target, ops):
    """Embed a local differentiable matrix using only native tensor views."""
    if tuple(qubits) == tuple(target):
        return matrix
    if len(qubits) == 1:
        identity = ops.array(((1, 0), (0, 1)))
        value = (
            matrix[..., :, None, :, None] * identity[None, :, None, :]
            if qubits[0] == target[0]
            else identity[:, None, :, None] * matrix[..., None, :, None, :]
        )
        return value.reshape(tuple(matrix.shape[:-2]) + (4, 4))
    rank = matrix.ndim - 2
    return ops.transpose(
        matrix.reshape(tuple(matrix.shape[:-2]) + (2, 2, 2, 2)),
        tuple(range(rank)) + (rank + 1, rank, rank + 3, rank + 2),
    ).reshape(matrix.shape)


def _group(operations, qubits, *, fold_constants=True):
    from .dense import _numpy_gate_matrix

    operations = tuple(operations)
    qubits = tuple(qubits)
    if not fold_constants:
        # Native compilers fold these small constant products themselves. Keep
        # Python cache locks and NumPy evaluation outside the captured graph.
        return GateGroup(qubits, operations, operations, ())
    parameters = tuple(
        sorted({name for op in operations for p in op.params for name in p.parameters})
    )
    if len(qubits) > 2:
        return GateGroup(operations[0].qubits, operations, operations, parameters)
    pieces, combined, kernel = [], None, get_compute_kernel()
    has_budget = kernel.policy.max_memory_mb is not None

    def flush():
        nonlocal combined
        if combined is not None:
            pieces.append(_fixed_matrix_from_array(combined))
            combined = None

    try:
        for operation in operations:
            if any(p.parameters for p in operation.params):
                flush()
                pieces.append(operation)
                continue
            matrix = _numpy_gate_matrix(
                operation.name, [p.evaluate({}) for p in operation.params], operation.matrix
            )
            matrix = embed_numpy(matrix, operation.qubits, qubits)
            if combined is None:
                combined = matrix
            elif has_budget:
                combined = kernel.matmul(matrix, combined)
            else:
                combined = matrix @ combined
        flush()
    except ResourceError:
        # Fusion is optional: a small budget may admit each original gate while
        # excluding a temporary local matrix product.
        pieces = list(operations)
    return GateGroup(qubits, operations, tuple(pieces), parameters)


def _order_window(gates):
    """Choose ready gates sharing the current local operator, preserving wire order."""
    n_g = len(gates)
    if n_g < 3:
        return gates
    support_masks = []
    all_mask = 0
    positions = {}
    for op in gates:
        m = 0
        for q in op.qubits:
            if q not in positions:
                positions[q] = len(positions)
            m |= 1 << positions[q]
        support_masks.append(m)
        all_mask |= m
    if all_mask.bit_count() <= 2:
        return gates

    previous = {}
    successors = [[] for _ in range(n_g)]
    indegree = [0] * n_g
    ready = set()
    for i, op in enumerate(gates):
        parents = set()
        for q in op.qubits:
            prev = previous.get(q)
            if prev is not None:
                parents.add(prev)
            previous[q] = i
        if parents:
            indegree[i] = len(parents)
            for parent in parents:
                successors[parent].append(i)
        else:
            ready.add(i)

    ordered = []
    active = 0
    while ready:
        # Prefer no expansion, then one additional wire. Source order resolves ties.
        if active:
            best_idx = -1
            best_count = 1 << 30
            for i in ready:
                cnt = (active | support_masks[i]).bit_count()
                if cnt < best_count or (cnt == best_count and i < best_idx):
                    best_count = cnt
                    best_idx = i
            if best_count > 2:
                best_idx = min(ready)
                active = support_masks[best_idx]
            else:
                active |= support_masks[best_idx]
            index = best_idx
        else:
            index = min(ready)
            active = support_masks[index]
        ordered.append(gates[index])
        ready.remove(index)
        for child in successors[index]:
            deg = indegree[child] - 1
            indegree[child] = deg
            if deg == 0:
                ready.add(child)
    return ordered


def _dependency_order(operations):
    window = []
    for operation in operations:
        if operation.name == "barrier" or len(operation.qubits) > 2:
            yield from _order_window(window)
            window.clear()
            yield operation
        else:
            window.append(operation)
            if len(window) == 64:
                yield from _order_window(window)
                window.clear()
    yield from _order_window(window)


def _validate_unitary_ops(operations) -> None:
    for op in operations:
        if op.name == "barrier":
            continue
        if (
            op.name not in UNITARY_GATES
            or getattr(op, "condition", None) is not None
            or getattr(op, "blocks", ())
            or getattr(op, "kraus", None) is not None
        ):
            raise ValidationError(
                f"Gate fusion only supports unitary operations and barriers, got {op.name!r}."
            )


def _program(operations, *, fold_constants=True):
    groups, pending, wires = [], [], []

    def flush():
        nonlocal pending, wires
        if pending:
            groups.append(_group(pending, sorted(wires), fold_constants=fold_constants))
            pending, wires = [], []

    for operation in _dependency_order(operations) if fold_constants else operations:
        if operation.name == "barrier":
            flush()
            continue
        combined = wires + [q for q in operation.qubits if q not in wires]
        if len(combined) > 2 or len(pending) >= 64:
            flush()
        if len(operation.qubits) > 2:
            groups.append(_group((operation,), operation.qubits, fold_constants=fold_constants))
            continue
        pending.append(operation)
        for qubit in operation.qubits:
            if qubit not in wires:
                wires.append(qubit)
    flush()
    return FusionProgram(operations, tuple(groups))


class DiagonalGroup(NamedTuple):
    qubits: tuple
    operations: tuple
    parameters: tuple
    terms: tuple = ()
    angles: tuple = ()


_DIAGONAL = frozenset("z s sdg t tdg p rz cz cp crz rzz".split())


def _diagonal_group(wires, operations, width=None, *, fold_constants=True):
    parameters = (
        tuple(sorted({p for op in operations for expr in op.params for p in expr.parameters}))
        if fold_constants
        else ()
    )
    terms, angles = [], []
    if width is not None:
        from .dense import _FIXED

        for op in operations:
            bits = tuple(1 << (width - 1 - q) for q in op.qubits)
            ones, a, b = sum(bits), 0, 0
            real, imag, index = 1.0, 0.0, -1
            if op.name in {"rz", "rzz", "crz"}:
                ones = bits[0] if op.name == "crz" else 0
                a, b = bits[-1], bits[0] if op.name == "rzz" else 0
            if op.params:
                index = len(angles)
                angles.append((op.params[0], 0.5 if a else 1.0))
            else:
                value = _FIXED[op.name][-1, -1]
                real, imag = float(value.real), float(value.imag)
            terms.append((ones, a, b, index, real, imag))
    return DiagonalGroup(
        tuple(sorted(wires)),
        tuple(operations),
        parameters,
        tuple(terms),
        tuple(angles),
    )


def _phase_program(operations, width=None, *, fold_constants=True):
    # Keep the ordinary scheduler for short runs. Longer diagonal runs commute
    # and need only one amplitude multiply per block, including distant wires.
    groups, pending, gates = [], [], []

    def flush():
        if len(gates) < 4 or len({q for op in gates for q in op.qubits}) <= 2:
            pending.extend(gates)
            gates.clear()
            return
        if pending:
            groups.extend(_program(tuple(pending), fold_constants=fold_constants).groups)
            pending.clear()
        wires, block = [], []
        for op in gates:
            # CUDA predicates need no table indexed by the union of the wires.
            combined = wires + [q for q in op.qubits if q not in wires]
            full = (
                len(block) >= 16 if width is not None else (len(combined) > 8 or len(block) >= 256)
            )
            if full:
                groups.append(_diagonal_group(wires, block, width, fold_constants=fold_constants))
                combined, block = list(op.qubits), []
            wires = combined
            block.append(op)
        groups.append(_diagonal_group(wires, block, width, fold_constants=fold_constants))
        gates.clear()

    for op in operations:
        if op.name in _DIAGONAL:
            gates.append(op)
        else:
            if gates:
                flush()
            pending.append(op)
    if gates:
        flush()
    if pending:
        groups.extend(_program(tuple(pending), fold_constants=fold_constants).groups)
    return FusionProgram(operations, tuple(groups))


def fusion_program(operations, num_qubits, *, phase_blocks=False, device_blocks=False):
    operations = operations if isinstance(operations, tuple) else tuple(operations)
    _validate_unitary_ops(operations)
    if _torch_compiling():
        return (
            _phase_program(operations, num_qubits if device_blocks else None, fold_constants=False)
            if phase_blocks or device_blocks
            else _program(operations, fold_constants=False)
        )

    return get_compute_kernel().plan(
        "gate-fusion",
        (id(operations), num_qubits, phase_blocks, device_blocks),
        lambda: (
            _phase_program(operations, num_qubits if device_blocks else None)
            if phase_blocks or device_blocks
            else _program(operations)
        ),
    )


_EYE_CACHE = {k: np.eye(1 << k, dtype=np.complex128) for k in (1, 2, 3)}
for _eye in _EYE_CACHE.values():
    _eye.flags.writeable = False


@lru_cache(maxsize=256)
def _embed_nd_plan(qubits: tuple[int, ...], target: tuple[int, ...]):
    m = len(target)
    spectators = tuple(q for q in target if q not in qubits)
    order = qubits + spectators
    pos = {q: i for i, q in enumerate(order)}
    perm_out = tuple(pos[q] for q in target)
    perm_in = tuple(m + pos[q] for q in target)
    return len(spectators), perm_out + perm_in


def embed_numpy_nd(matrix, qubits, target):
    """Embed a (..., 2**k, 2**k) matrix on `qubits` into the ordered target wires."""
    qubits_t = tuple(qubits)
    target_t = tuple(target)
    if qubits_t == target_t:
        return matrix
    m = len(target_t)
    if m == 2:
        return embed_numpy(matrix, qubits_t, target_t)
    batch = matrix.shape[:-2]
    rank = len(batch)
    n_spec, base_perm = _embed_nd_plan(qubits_t, target_t)
    if n_spec:
        eye = _EYE_CACHE.get(n_spec)
        if eye is None or eye.dtype != matrix.dtype:
            eye = np.eye(1 << n_spec, dtype=matrix.dtype)
        expanded = (matrix[..., :, None, :, None] * eye[None, :, None, :]).reshape(
            batch + (2,) * (2 * m)
        )
    else:
        expanded = matrix.reshape(batch + (2,) * (2 * m))
    perm = tuple(range(rank)) + tuple(rank + p for p in base_perm) if rank else base_perm
    return np.ascontiguousarray(expanded.transpose(perm).reshape(batch + (1 << m, 1 << m)))


@dataclass(frozen=True)
class FusedGateBlock:
    """Greedy local unitary block with optional pre-folded constant sub-blocks."""

    qubits: tuple[int, ...]
    operations: tuple
    pieces: tuple
    parameters: tuple[str, ...]
    is_diagonal: bool = False


def _fuse_block_group(operations, qubits, *, max_qubits=3, fold_constants=True):
    from .dense import _numpy_gate_matrix

    operations = tuple(operations)
    raw_qubits = tuple(qubits)
    parameters = tuple(
        sorted({name for op in operations for p in op.params for name in p.parameters})
    )
    if len(raw_qubits) > max_qubits:
        return GateGroup(operations[0].qubits, operations, operations, parameters)
    qubits = tuple(sorted(raw_qubits))
    if not fold_constants:
        return GateGroup(qubits, operations, operations, parameters)
    pieces, combined, kernel = [], None, get_compute_kernel()
    has_budget = kernel.policy.max_memory_mb is not None

    def flush():
        nonlocal combined
        if combined is not None:
            pieces.append(_fixed_matrix_from_array(combined))
            combined = None

    try:
        for operation in operations:
            if any(p.parameters for p in operation.params):
                flush()
                pieces.append(operation)
                continue
            matrix = _numpy_gate_matrix(
                operation.name, [p.evaluate({}) for p in operation.params], operation.matrix
            )
            matrix = embed_numpy_nd(matrix, operation.qubits, qubits)
            if combined is None:
                combined = matrix
            elif has_budget:
                combined = kernel.matmul(matrix, combined)
            else:
                combined = matrix @ combined
        flush()
    except ResourceError:
        pieces = list(operations)
    return GateGroup(qubits, operations, tuple(pieces), parameters)


_SMALL_WIRE_BITS = tuple(1 << q for q in range(512))


def _window_wire_bits(gates, num_qubits):
    """Encode the wires of one fusion window, retaining one empty bit per physical gap."""
    if num_qubits <= len(_SMALL_WIRE_BITS):
        return _SMALL_WIRE_BITS, None
    wires = []
    bits = {}
    for q in sorted({q for op in gates for q in op.qubits}):
        if wires and q != wires[-1] + 1:
            wires.append(-1)
        bits[q] = 1 << len(wires)
        wires.append(q)
    return bits, wires


def _mask_to_qubits(mask: int, wires_by_bit=None) -> list[int]:
    wires = []
    while mask:
        low = mask & -mask
        pos = low.bit_length() - 1
        wires.append(pos if wires_by_bit is None else wires_by_bit[pos])
        mask ^= low
    return wires


def _greedy_fuse_window(gates, num_qubits, *, max_qubits=3, max_block_ops=64, fold_constants=True):
    """Dependency-DAG greedy 2Q/3Q/4Q gate fusion preserving exact topological semantics."""
    if not gates:
        return []
    n_g = len(gates)
    previous = {}
    successors = [[] for _ in range(n_g)]
    indegree = [0] * n_g
    ready = set()
    support_masks = [0] * n_g
    support_sizes = [0] * n_g
    wire_bits, wires_by_bit = _window_wire_bits(gates, num_qubits)
    for i, op in enumerate(gates):
        mask = 0
        parents = set()
        for q in op.qubits:
            mask |= wire_bits[q]
            prev = previous.get(q)
            if prev is not None:
                parents.add(prev)
            previous[q] = i
        support_masks[i] = mask
        support_sizes[i] = len(op.qubits)
        if parents:
            indegree[i] = len(parents)
            for parent in parents:
                successors[parent].append(i)
        else:
            ready.add(i)

    def _pop_gate(idx):
        ready.remove(idx)
        for child in successors[idx]:
            deg = indegree[child] - 1
            indegree[child] = deg
            if deg == 0:
                ready.add(child)

    blocks = []
    while ready:
        seed = min(ready)
        wire_mask = support_masks[seed]
        wire_count = support_sizes[seed]
        block = [gates[seed]]
        _pop_gate(seed)
        while len(block) < max_block_ops and ready:
            # Step A: zero-expansion absorption
            zero_exp = [i for i in ready if (support_masks[i] & ~wire_mask) == 0]
            if zero_exp:
                if len(zero_exp) > 1:
                    zero_exp.sort()
                for idx in zero_exp:
                    if len(block) >= max_block_ops:
                        break
                    block.append(gates[idx])
                    _pop_gate(idx)
                continue
            # Step B: controlled wire expansion up to max_qubits, preferring contiguous spans
            if wire_count >= max_qubits:
                break
            best = -1
            best_score = None
            best_nw = 0
            best_ready_la = 0
            for idx in ready:
                nw = wire_mask | support_masks[idx]
                nw_count = nw.bit_count()
                if nw_count > max_qubits:
                    continue
                is_gapped = 1 if (nw.bit_length() - (nw & -nw).bit_length() + 1) > nw_count else 0
                if best_score is not None and (nw_count, is_gapped) > best_score[:2]:
                    continue
                ready_la = 0
                for j in ready:
                    if j != idx and (support_masks[j] & ~nw) == 0:
                        ready_la += 1
                lookahead = ready_la
                for ch in successors[idx]:
                    if indegree[ch] == 1 and (support_masks[ch] & ~nw) == 0:
                        lookahead += 1
                score = (nw_count, is_gapped, -lookahead, idx)
                if best_score is None or score < best_score:
                    best_score = score
                    best = idx
                    best_nw = nw
                    best_ready_la = ready_la
            if best < 0:
                break
            if (
                max_qubits <= 3
                and best_score[0] == 3
                and support_sizes[best] < 3
                and num_qubits < 10
                and len(block) < 2
                and best_ready_la == 0
            ):
                break
            wire_mask = best_nw
            wire_count = best_score[0]
            block.append(gates[best])
            _pop_gate(best)
        blocks.append(
            _fuse_block_group(
                block,
                _mask_to_qubits(wire_mask, wires_by_bit),
                max_qubits=max_qubits,
                fold_constants=fold_constants,
            )
        )
    return blocks


def fuse_circuit_gates(
    operations,
    num_qubits,
    *,
    max_fused_qubits: int = 3,
    max_qubits: int | None = None,
    max_block_ops: int = 64,
    fold_constants: bool = True,
):
    """Group local unitary gates up to the requested width and available workspace."""
    effective_max = max_fused_qubits if max_qubits is None else max_qubits
    if isinstance(effective_max, bool) or not isinstance(effective_max, int) or effective_max < 1:
        raise ValueError("max_fused_qubits must be a positive integer >= 1.")
    effective_max = max(1, min(effective_max, num_qubits))
    if effective_max > 4 and fold_constants:
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            effective_max, exponent_scale=2, copies=2, label="gate fusion block"
        )
    if isinstance(max_block_ops, bool) or not isinstance(max_block_ops, int) or max_block_ops < 1:
        raise ValueError("max_block_ops must be an integer >= 1.")
    ops_tuple = operations if isinstance(operations, tuple) else tuple(operations)
    _validate_unitary_ops(ops_tuple)
    groups = []
    window = []
    for op in ops_tuple:
        if op.name == "barrier" or len(op.qubits) > effective_max:
            if window:
                groups.extend(
                    _greedy_fuse_window(
                        window,
                        num_qubits,
                        max_qubits=effective_max,
                        max_block_ops=max_block_ops,
                        fold_constants=fold_constants,
                    )
                )
                window.clear()
            if op.name != "barrier":
                groups.append(
                    _fuse_block_group(
                        (op,), op.qubits, max_qubits=effective_max, fold_constants=fold_constants
                    )
                )
        else:
            window.append(op)
            if len(window) >= 128:
                groups.extend(
                    _greedy_fuse_window(
                        window,
                        num_qubits,
                        max_qubits=effective_max,
                        max_block_ops=max_block_ops,
                        fold_constants=fold_constants,
                    )
                )
                window.clear()
    if window:
        groups.extend(
            _greedy_fuse_window(
                window,
                num_qubits,
                max_qubits=effective_max,
                max_block_ops=max_block_ops,
                fold_constants=fold_constants,
            )
        )
    return tuple(
        FusedGateBlock(
            qubits=g.qubits,
            operations=g.operations,
            pieces=g.pieces,
            parameters=g.parameters,
            is_diagonal=all(op.name in _DIAGONAL for op in g.operations),
        )
        for g in groups
    )


def _fusion_width_for_bytes(requested: int, num_qubits: int, available: int) -> int:
    """Bound fused width by three complex matrix workspaces, without exponential allocation."""
    entries = max(0, available) // (3 * 16)
    return max(1, min(requested, num_qubits, (entries.bit_length() - 1) // 2))
