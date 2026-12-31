"""Bounded exact expectation planning over causal cones and product components.

Components are separated by circuit connectivity, never by numeric thresholds
or an assumed absence of entanglement. Each local query uses either symbolic
Pauli arithmetic or dense simulation. Products use multiplication, not division,
so zero local expectations retain their correct derivatives.
"""

import json
import math
import weakref
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Mapping, Set
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from heapq import heapify, heappop, heappush
from threading import RLock
from types import MappingProxyType

import numpy as np

from ..compute._program import lower_program
from ..compute.kernel import get_compute_kernel, memory_budget, resolve_memory_budget_bytes
from ..errors import ConversionError, Diagnostic, ResourceError, ValidationError, conversion_error
from ..ir._clifford import CLIFFORD_GATES
from ..ir.compiler import _check_circuit_limits, circuit_stats
from ..ir.core import CHANNEL_GATES, Circuit, integer
from ..ir.observables import Hamiltonian, PauliString, SparsePauliString, _masks, _pauli_terms
from ..ir.parameters import Parameter, real
from ..runtime._scheduling import _evaluate_dense, _schedule_dense
from . import dense as _dense_mod
from .pauli import (
    _UNARY,
    PauliPlan,
    _Arena,
    _domain_expressions,
    _domain_marker,
    _evaluate_program,
    _prepare_bindings,
)
from .readout import _backward_cone, _causal_cone  # noqa: F401

_DEFAULT_EVALUATE_PROGRAM = _evaluate_program
_DEFAULT_EXPECTATION_FROM_STATE = _dense_mod._expectation_from_state
_DEFAULT_APPLY_MATRIX = _dense_mod._apply_matrix

_PARITY_LUT = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.uint8)
_UNARY_NP = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
}
_MEASUREMENT_GATES = frozenset({"measure", "reset"})
_PLAN_EVAL_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_plan_cache(plan: "ExpectationPlan") -> dict:
    cache = _PLAN_EVAL_CACHE.get(plan)
    if cache is None:
        cache = {}
        _PLAN_EVAL_CACHE[plan] = cache
    return cache


@dataclass(frozen=True, eq=False)
class CircuitAnalysis:
    """Single-pass structural summary and wire-operation index for a circuit."""

    num_qubits: int
    num_operations: int
    operations: tuple
    op_qubits: tuple[tuple[int, ...], ...]
    op_arity: tuple[int, ...]
    op_is_barrier: tuple[bool, ...]
    wire_positions: tuple[tuple[int, ...], ...] | Mapping[int, tuple[int, ...]]
    active_wire_count: int
    max_arity: int
    gate_weight_sum: int
    first_opaque_multiq: int | None
    has_noise: bool
    has_measurement: bool
    is_clifford: bool
    is_parameterized: bool
    has_entanglement: bool
    num_barriers: int
    num_two_qubit_gates: int


def analyze_circuit(circuit: Circuit) -> CircuitAnalysis:
    """Inspect a circuit in a single pass and build cached routing metadata."""
    ops = circuit.operations
    num_qubits = circuit.num_qubits
    n_ops = len(ops)
    wire_lists: dict[int, list[int]] = {}
    op_qubits: list[tuple[int, ...]] = [()] * n_ops
    op_arity: list[int] = [0] * n_ops
    op_is_barrier: list[bool] = [False] * n_ops

    max_arity = 1
    gate_weight_sum = 0
    first_opaque_multiq: int | None = None
    has_noise = False
    has_measurement = False
    is_clifford = True
    is_parameterized = False
    has_entanglement = False
    num_barriers = 0
    num_two_qubit_gates = 0

    for idx, op in enumerate(ops):
        name = op.name
        qubits = op.qubits
        arity = len(qubits)
        op_qubits[idx] = qubits
        op_arity[idx] = arity
        if arity > max_arity:
            max_arity = arity

        if name == "barrier":
            op_is_barrier[idx] = True
            num_barriers += 1
            continue

        gate_weight_sum += 1 << arity
        for wire in qubits:
            wire_lists.setdefault(wire, []).append(idx)

        if arity > 1:
            has_entanglement = True
            if arity == 2:
                num_two_qubit_gates += 1
            if first_opaque_multiq is None and name == "unitary":
                first_opaque_multiq = idx

        if op.params:
            is_parameterized = True

        if name in CHANNEL_GATES:
            has_noise = True
            is_clifford = False
        elif name in _MEASUREMENT_GATES or op.clbits:
            has_measurement = True
            is_clifford = False
        elif name not in CLIFFORD_GATES:
            is_clifford = False

    active_wire_count = len(wire_lists)
    # Dense wire offsets are useful when the active register is sufficiently
    # populated and the additional index fits the metadata workspace.
    dense_bytes = 8 * num_qubits
    sparse_bytes = 96 * active_wire_count
    if dense_bytes <= min(sparse_bytes, resolve_memory_budget_bytes()):
        wire_positions = tuple(tuple(wire_lists.get(q, ())) for q in range(num_qubits))
    else:
        wire_positions = MappingProxyType({q: tuple(pos) for q, pos in wire_lists.items()})

    return CircuitAnalysis(
        num_qubits=num_qubits,
        num_operations=n_ops,
        operations=ops,
        op_qubits=tuple(op_qubits),
        op_arity=tuple(op_arity),
        op_is_barrier=tuple(op_is_barrier),
        wire_positions=wire_positions,
        active_wire_count=active_wire_count,
        max_arity=max_arity,
        gate_weight_sum=gate_weight_sum,
        first_opaque_multiq=first_opaque_multiq,
        has_noise=has_noise,
        has_measurement=has_measurement,
        is_clifford=is_clifford,
        is_parameterized=is_parameterized,
        has_entanglement=has_entanglement,
        num_barriers=num_barriers,
        num_two_qubit_gates=num_two_qubit_gates,
    )


def _indexed_backward_cone(analysis: CircuitAnalysis, support_mask: int) -> tuple[int, ...]:
    """Compute the backward causal cone using a precomputed per-wire index."""
    if not support_mask or analysis.active_wire_count == 0:
        return ()

    wire_positions = analysis.wire_positions
    if isinstance(wire_positions, Mapping):
        live = {q for q in wire_positions if support_mask >> q & 1}
        return tuple(_backward_cone(analysis.operations, live, wire_positions))[::-1]
    op_qubits = analysis.op_qubits
    op_is_barrier = analysis.op_is_barrier
    active_wire_count = analysis.active_wire_count

    pending = []
    live_mask = support_mask
    rem = support_mask
    while rem:
        low = rem & -rem
        wire = low.bit_length() - 1
        rem ^= low
        pos = wire_positions[wire]
        if pos:
            slot = len(pos) - 1
            pending.append((-pos[slot], wire, slot))

    active = len(pending)
    if active == 0:
        return ()

    stop = analysis.num_operations
    rev_indices: list[int] = []
    heapify(pending)
    while pending and active < active_wire_count:
        neg_index, wire, slot = heappop(pending)
        if slot:
            prev_slot = slot - 1
            heappush(pending, (-wire_positions[wire][prev_slot], wire, prev_slot))
        index = -neg_index
        if index == stop:
            continue
        stop = index
        rev_indices.append(index)
        for q in op_qubits[index]:
            qbit = 1 << q
            if live_mask & qbit:
                continue
            live_mask |= qbit
            wpos = wire_positions[q]
            prev = bisect_left(wpos, index) - 1
            if prev >= 0:
                heappush(pending, (-wpos[prev], q, prev))
            active += 1

    if active == active_wire_count:
        for index in range(stop - 1, -1, -1):
            if not op_is_barrier[index]:
                rev_indices.append(index)

    rev_indices.reverse()
    return tuple(rev_indices)


def _components_fast(op_qubits, indices, num_qubits):
    """Partition active operations into connected wire components."""
    if not indices:
        return 0, ()

    parent = list(range(num_qubits))
    seen_mask = 0

    for index in indices:
        qubits = op_qubits[index]
        q0 = qubits[0]
        seen_mask |= 1 << q0
        root = q0
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        for q in qubits[1:]:
            seen_mask |= 1 << q
            r = q
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            if r != root:
                parent[r] = root

    wires: dict[int, list[int]] = {}
    rem = seen_mask
    while rem:
        low = rem & -rem
        q = low.bit_length() - 1
        rem ^= low
        r = q
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        bucket = wires.get(r)
        if bucket is None:
            wires[r] = [q]
        else:
            bucket.append(q)

    if len(wires) == 1:
        sole_wires = next(iter(wires.values()))
        return seen_mask, ((tuple(sole_wires), indices),)

    operations: dict[int, list[int]] = {root: [] for root in wires}
    for index in indices:
        r = op_qubits[index][0]
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        operations[r].append(index)

    return seen_mask, tuple((tuple(wires[root]), tuple(operations[root])) for root in wires)


def _materialize_ops(ops, qubits, indices):
    if qubits == tuple(range(len(qubits))):
        return Circuit(len(qubits), tuple(ops[i] for i in indices))
    mapping = {q: i for i, q in enumerate(qubits)}
    operations = []
    for index in indices:
        op = ops[index]
        target = tuple(mapping[q] for q in op.qubits)
        operations.append(op if target == op.qubits else replace(op, qubits=target))
    return Circuit(len(qubits), tuple(operations))


def _parity_u64(values: np.ndarray) -> np.ndarray:
    """Compute bitwise popcount parity (0 or 1) for a uint64 array."""
    x = values ^ (values >> np.uint64(32))
    x ^= x >> np.uint64(16)
    x ^= x >> np.uint64(8)
    return _PARITY_LUT[x & np.uint64(0xFF)]


def _parity_u32(values: np.ndarray) -> np.ndarray:
    """Compute bitwise popcount parity (0 or 1) for a uint32 array."""
    x = values ^ (values >> np.uint32(16))
    x ^= x >> np.uint32(8)
    return _PARITY_LUT[x & np.uint32(0xFF)]


def _parity_sign_matrix(
    basis: np.ndarray, signs: tuple[int, ...], scales: tuple[float, ...] | None = None
) -> np.ndarray:
    """Build a (len(basis), len(signs)) float64 sign/weight matrix."""
    if basis.dtype == np.uint32:
        sign_arr = np.asarray(signs, dtype=np.uint32)
        masked = basis[:, None] & sign_arr[None, :]
        parity = _parity_u32(masked)
    else:
        sign_arr = np.asarray(signs, dtype=np.uint64)
        masked = basis[:, None] & sign_arr[None, :]
        parity = _parity_u64(masked)
    weights = np.where(parity, -1.0, 1.0)
    if scales is not None:
        weights *= np.asarray(scales, dtype=np.float64)[None, :]
    return weights


def state_probabilities(state, *, normalize: bool = False) -> np.ndarray:
    """Compute measurement probabilities from a statevector without abs() copies."""
    arr = np.asarray(state)
    probs = arr.real * arr.real + arr.imag * arr.imag
    if normalize:
        total = np.sum(probs, axis=-1, keepdims=True)
        probs = probs / total
    return probs


@lru_cache(maxsize=16)
def _bitstring_table(num_qubits: int) -> tuple[str, ...]:
    if num_qubits == 0:
        return ("",)
    fmt = f"0{num_qubits}b"
    return tuple(format(i, fmt) for i in range(1 << num_qubits))


def _format_counts_dict(
    indices_nz: np.ndarray, counts_nz: np.ndarray, num_qubits: int
) -> dict[str, int]:
    if num_qubits <= 12:
        table = _bitstring_table(num_qubits)
        return {table[k]: v for k, v in zip(indices_nz.tolist(), counts_nz.tolist(), strict=False)}
    fmt = f"0{num_qubits}b"
    return {
        format(k, fmt): v for k, v in zip(indices_nz.tolist(), counts_nz.tolist(), strict=False)
    }


def sample_statevector(
    state,
    shots: int,
    *,
    seed=None,
    num_qubits: int | None = None,
    return_counts: bool = True,
):
    """Vectorized shot sampling with multinomial/inverse-CDF dispatch and bit-packed counting."""
    shots = integer(shots, "shots", 1)
    arr = np.asarray(state)
    if arr.ndim != 1 or arr.size == 0 or (arr.size & (arr.size - 1)) != 0:
        raise ValidationError("Statevector must be a 1D array of power-of-two length.")
    width = arr.size.bit_length() - 1
    if num_qubits is None:
        num_qubits = width
    else:
        num_qubits = integer(num_qubits, "num_qubits", 0)
        if (1 << num_qubits) != arr.size:
            raise ValidationError("num_qubits does not match the statevector dimension.")

    probs = arr.real * arr.real + arr.imag * arr.imag
    total = float(probs.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError("Statevector probabilities must sum to a positive finite value.")
    if abs(total - 1.0) > 1e-12:
        probs = probs / total

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    if return_counts and shots >= (arr.size >> 2) and arr.size <= 65536:
        if arr.size == 1:
            return {_bitstring_table(num_qubits)[0]: int(shots)}
        prefix_sum = float(probs[:-1].sum())
        if prefix_sum <= 1.0:
            counts_arr = rng.multinomial(shots, probs)
            nz = np.flatnonzero(counts_arr)
            return _format_counts_dict(nz, counts_arr[nz], num_qubits)
        norm_probs = probs / float(probs.sum())
        if float(norm_probs[:-1].sum()) <= 1.0:
            counts_arr = rng.multinomial(shots, norm_probs)
            nz = np.flatnonzero(counts_arr)
            return _format_counts_dict(nz, counts_arr[nz], num_qubits)

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = rng.random(shots)
    indices = np.searchsorted(cdf, u, side="right")
    np.minimum(indices, arr.size - 1, out=indices)

    if not return_counts:
        return indices

    if arr.size <= 65536:
        counts_arr = np.bincount(indices, minlength=0)
        nz = np.flatnonzero(counts_arr)
        return _format_counts_dict(nz, counts_arr[nz], num_qubits)

    uniq, cnts = np.unique(indices, return_counts=True)
    return _format_counts_dict(uniq, cnts, num_qubits)


@dataclass(frozen=True, eq=False)
class _OffDiagGroup:
    flip: int
    pivot: int
    even_obs: tuple[int, ...]
    even_signs: tuple[int, ...]
    even_scales: tuple[float, ...]
    odd_obs: tuple[int, ...]
    odd_signs: tuple[int, ...]
    odd_scales: tuple[float, ...]
    idx: np.ndarray | None
    idx_flip: np.ndarray | None
    w_even: np.ndarray | None
    w_odd: np.ndarray | None


@dataclass(frozen=True, eq=False)
class _CompiledPauliReadouts:
    num_qubits: int
    count: int
    words: tuple[str, ...]
    identity_obs: tuple[int, ...]
    diag_obs: tuple[int, ...]
    diag_signs: tuple[int, ...]
    w_diag: np.ndarray | None
    off_groups: tuple[_OffDiagGroup, ...]


def _readout_table_bytes(compiled: _CompiledPauliReadouts) -> int:
    return (compiled.w_diag.nbytes if compiled.w_diag is not None else 0) + sum(
        arr.nbytes
        for group in compiled.off_groups
        for arr in (group.idx, group.idx_flip, group.w_even, group.w_odd)
        if arr is not None
    )


_READOUT_CACHE: OrderedDict = OrderedDict()
_READOUT_CACHE_BYTES = 0
_READOUT_CACHE_LOCK = RLock()


def _compile_pauli_readouts(
    num_qubits: int,
    paulis: tuple[str, ...],
    *,
    table_budget_bytes: int | None = None,
) -> _CompiledPauliReadouts:
    """Reuse readout tables subject to byte and entry budgets, not wire count."""
    global _READOUT_CACHE_BYTES
    policy = get_compute_kernel().policy
    cache_bytes = policy.cache_bytes
    if policy.max_memory_mb is not None:
        cache_bytes = min(cache_bytes, int(policy.max_memory_mb * 2**20) // 8)
    remaining = (
        cache_bytes if table_budget_bytes is None else min(cache_bytes, max(0, table_budget_bytes))
    )
    key = (num_qubits, paulis, remaining)
    with _READOUT_CACHE_LOCK:
        while _READOUT_CACHE and (
            _READOUT_CACHE_BYTES > cache_bytes or len(_READOUT_CACHE) > policy.cache_entries
        ):
            _, (_, cost) = _READOUT_CACHE.popitem(last=False)
            _READOUT_CACHE_BYTES -= cost
        cached = _READOUT_CACHE.get(key)
        if cached is not None:
            _READOUT_CACHE.move_to_end(key)
            return cached[0]
        compiled = _build_pauli_readouts(num_qubits, paulis, remaining)
        # Include a conservative estimate of key and Python routing metadata.
        cost = _readout_table_bytes(compiled) + sum(len(word) + 256 for word in paulis) + 256
        if policy.cache_entries and cost <= cache_bytes:
            while _READOUT_CACHE and (
                _READOUT_CACHE_BYTES + cost > cache_bytes
                or len(_READOUT_CACHE) >= policy.cache_entries
            ):
                _, (_, evicted) = _READOUT_CACHE.popitem(last=False)
                _READOUT_CACHE_BYTES -= evicted
            _READOUT_CACHE[key] = (compiled, cost)
            _READOUT_CACHE_BYTES += cost
        return compiled


def _build_pauli_readouts(
    num_qubits: int,
    paulis: tuple[str, ...],
    remaining: int,
) -> _CompiledPauliReadouts:
    """Group Pauli strings by flip mask and precompile affordable sign tables."""
    identity_obs: list[int] = []
    diag_obs: list[int] = []
    diag_signs: list[int] = []
    off_map: dict[int, tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]] = {}

    for idx, word in enumerate(paulis):
        flip, sign = _masks(word[::-1])
        if flip == 0:
            if sign == 0:
                identity_obs.append(idx)
            else:
                diag_obs.append(idx)
                diag_signs.append(sign)
        else:
            y_cnt = word.count("Y")
            scale = 2.0 * (-1.0 if (y_cnt & 2) else 1.0)
            bucket = off_map.get(flip)
            if bucket is None:
                bucket = ([], [])
                off_map[flip] = bucket
            if y_cnt & 1:
                bucket[1].append((idx, sign, -scale))
            else:
                bucket[0].append((idx, sign, scale))

    dim = 1 << num_qubits
    w_diag: np.ndarray | None = None
    index_dtype = np.uint32 if num_qubits <= 32 else np.uint64
    if diag_obs and dim * (8 + 32 * len(diag_obs)) <= remaining:
        basis = np.arange(dim, dtype=index_dtype)
        w_diag = _parity_sign_matrix(basis, tuple(diag_signs))
        remaining -= w_diag.nbytes
        del basis

    half_dim = dim >> 1
    off_groups: list[_OffDiagGroup] = []
    for flip, (even_list, odd_list) in off_map.items():
        pivot = 1 << (flip.bit_length() - 1)
        even_obs = tuple(item[0] for item in even_list)
        even_signs = tuple(item[1] for item in even_list)
        even_scales = tuple(item[2] for item in even_list)
        odd_obs = tuple(item[0] for item in odd_list)
        odd_signs = tuple(item[1] for item in odd_list)
        odd_scales = tuple(item[2] for item in odd_list)

        idx_arr = None
        idx_flip_arr = None
        w_even = None
        w_odd = None
        total_k = len(even_obs) + len(odd_obs)
        if half_dim * (64 + 32 * total_k) <= remaining:
            half_arange = np.arange(half_dim, dtype=np.intp)
            idx_arr = ((half_arange & -pivot) << 1) | (half_arange & (pivot - 1))
            idx_flip_arr = idx_arr ^ flip
            idx_unsigned = idx_arr.astype(index_dtype, copy=False)
            if even_obs:
                w_even = _parity_sign_matrix(idx_unsigned, even_signs, even_scales)
            if odd_obs:
                w_odd = _parity_sign_matrix(idx_unsigned, odd_signs, odd_scales)
            remaining -= sum(
                arr.nbytes for arr in (idx_arr, idx_flip_arr, w_even, w_odd) if arr is not None
            )
            del half_arange, idx_unsigned

        off_groups.append(
            _OffDiagGroup(
                flip=flip,
                pivot=pivot,
                even_obs=even_obs,
                even_signs=even_signs,
                even_scales=even_scales,
                odd_obs=odd_obs,
                odd_signs=odd_signs,
                odd_scales=odd_scales,
                idx=idx_arr,
                idx_flip=idx_flip_arr,
                w_even=w_even,
                w_odd=w_odd,
            )
        )

    return _CompiledPauliReadouts(
        num_qubits=num_qubits,
        count=len(paulis),
        words=paulis,
        identity_obs=tuple(identity_obs),
        diag_obs=tuple(diag_obs),
        diag_signs=tuple(diag_signs),
        w_diag=w_diag,
        off_groups=tuple(off_groups),
    )


def _native_readouts_available(state: np.ndarray, num_qubits: int) -> bool:
    native = _dense_mod._cpu_kernels
    return (
        native is not None
        and hasattr(native, "expectation_pauli_z_batch")
        and hasattr(native, "pauli_expectation_batch")
        and state.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and num_qubits <= 63
    )


def _evaluate_paulis_from_state_numpy(
    state: np.ndarray, compiled: _CompiledPauliReadouts
) -> np.ndarray:
    """Evaluate a compiled batch of Pauli strings on a shared NumPy statevector."""
    batch_shape = state.shape[:-1]
    out = np.empty(batch_shape + (compiled.count,), dtype=np.float64)
    if state.size == 0 or compiled.count == 0:
        return out

    dim = state.shape[-1]
    rows = max(1, math.prod(batch_shape))

    # The native matrix-free batch avoids allocating sign tables or gathered
    # states. Retain the portable NumPy path for other dtypes/layouts/builds.
    if _native_readouts_available(state, compiled.num_qubits):
        results = _dense_mod._numpy_grouped_z_readouts(state, compiled.words)
        for i, word in enumerate(compiled.words):
            out[..., i] = results[word]
        return out

    if compiled.identity_obs or compiled.diag_obs:
        if compiled.w_diag is not None:
            probs = state.real * state.real + state.imag * state.imag
            if compiled.identity_obs:
                norm = np.sum(probs, axis=-1)
                for o_idx in compiled.identity_obs:
                    out[..., o_idx] = norm
            diag_vals = np.matmul(probs, compiled.w_diag)
            if len(compiled.diag_obs) == compiled.count:
                out[...] = diag_vals
            else:
                out[..., list(compiled.diag_obs)] = diag_vals
        elif compiled.diag_obs:
            tile = max(1, min(dim, (1 << 18) // (16 * rows + 8 * len(compiled.diag_obs) + 32)))
            diag_acc = np.zeros(batch_shape + (len(compiled.diag_obs),), dtype=np.float64)
            norm_acc = np.zeros(batch_shape, dtype=np.float64) if compiled.identity_obs else None
            sign_arr = np.asarray(compiled.diag_signs, dtype=np.uint64)
            for start in range(0, dim, tile):
                end = min(dim, start + tile)
                s = state[..., start:end]
                probs = s.real * s.real + s.imag * s.imag
                if norm_acc is not None:
                    norm_acc += np.sum(probs, axis=-1)
                basis = np.arange(start, end, dtype=np.uint64)
                parity = _parity_u64(basis[:, None] & sign_arr[None, :])
                w_tile = np.where(parity, -1.0, 1.0)
                diag_acc += np.matmul(probs, w_tile)
            if norm_acc is not None:
                for o_idx in compiled.identity_obs:
                    out[..., o_idx] = norm_acc
            out[..., list(compiled.diag_obs)] = diag_acc
        else:
            probs = state.real * state.real + state.imag * state.imag
            norm = np.sum(probs, axis=-1)
            for o_idx in compiled.identity_obs:
                out[..., o_idx] = norm

    half_dim = dim >> 1
    for grp in compiled.off_groups:
        if grp.idx is not None:
            prod = np.conj(state[..., grp.idx_flip]) * state[..., grp.idx]
            if grp.w_even is not None:
                out[..., list(grp.even_obs)] = np.matmul(prod.real, grp.w_even)
            if grp.w_odd is not None:
                out[..., list(grp.odd_obs)] = np.matmul(prod.imag, grp.w_odd)
        else:
            k_even = len(grp.even_obs)
            k_odd = len(grp.odd_obs)
            tile = max(1, min(half_dim, (1 << 18) // (32 * rows + 8 * (k_even + k_odd) + 48)))
            even_acc = np.zeros(batch_shape + (k_even,), dtype=np.float64) if k_even else None
            odd_acc = np.zeros(batch_shape + (k_odd,), dtype=np.float64) if k_odd else None
            pivot = grp.pivot
            flip = grp.flip
            even_signs_u64 = np.asarray(grp.even_signs, dtype=np.uint64) if k_even else None
            even_scales = np.asarray(grp.even_scales, dtype=np.float64) if k_even else None
            odd_signs_u64 = np.asarray(grp.odd_signs, dtype=np.uint64) if k_odd else None
            odd_scales = np.asarray(grp.odd_scales, dtype=np.float64) if k_odd else None
            for start in range(0, half_dim, tile):
                end = min(half_dim, start + tile)
                half = np.arange(start, end, dtype=np.int64)
                idx = ((half & -pivot) << 1) | (half & (pivot - 1))
                prod = np.conj(state[..., idx ^ flip]) * state[..., idx]
                idx_u64 = idx.astype(np.uint64, copy=False)
                if even_acc is not None:
                    parity = _parity_u64(idx_u64[:, None] & even_signs_u64[None, :])
                    w_e = np.where(parity, -1.0, 1.0) * even_scales[None, :]
                    even_acc += np.matmul(prod.real, w_e)
                if odd_acc is not None:
                    parity = _parity_u64(idx_u64[:, None] & odd_signs_u64[None, :])
                    w_o = np.where(parity, -1.0, 1.0) * odd_scales[None, :]
                    odd_acc += np.matmul(prod.imag, w_o)
            if even_acc is not None:
                out[..., list(grp.even_obs)] = even_acc
            if odd_acc is not None:
                out[..., list(grp.odd_obs)] = odd_acc

    return out


def evaluate_pauli_expectations(state, observables, num_qubits: int | None = None) -> np.ndarray:
    """Evaluate multiple PauliString or Hamiltonian observables on one shared statevector."""
    arr = np.asarray(state)
    if arr.ndim < 1 or arr.shape[-1] == 0 or (arr.shape[-1] & (arr.shape[-1] - 1)) != 0:
        raise ValidationError("Statevector last axis must have power-of-two length.")
    width = arr.shape[-1].bit_length() - 1
    if num_qubits is None:
        num_qubits = width
    else:
        num_qubits = integer(num_qubits, "num_qubits", 0)
        if (1 << num_qubits) != arr.shape[-1]:
            raise ValidationError("num_qubits does not match the statevector dimension.")

    obs_list = tuple(observables)
    if not obs_list:
        return np.empty(arr.shape[:-1] + (0,), dtype=np.float64)

    unique_paulis: dict[str, int] = {}
    contractions: list[list[tuple[int, float]]] = []
    for ob in obs_list:
        if isinstance(ob, str):
            ob = PauliString(ob)
        terms = ob.terms if isinstance(ob, Hamiltonian) else (ob,)
        items: list[tuple[int, float]] = []
        for term in terms:
            if not isinstance(term, PauliString) or len(term.paulis) != num_qubits:
                raise ValidationError("Observable width must match the statevector.")
            if term.coefficient:
                slot = unique_paulis.setdefault(term.paulis, len(unique_paulis))
                items.append((slot, float(term.coefficient)))
        contractions.append(items)

    if not unique_paulis:
        return np.zeros(arr.shape[:-1] + (len(obs_list),), dtype=np.float64)

    compiled = _compile_pauli_readouts(
        num_qubits,
        tuple(unique_paulis),
        table_budget_bytes=0 if _native_readouts_available(arr, num_qubits) else None,
    )
    raw = _evaluate_paulis_from_state_numpy(arr, compiled)

    # Fast path: 1-to-1 unit-coefficient PauliStrings
    if len(obs_list) == len(unique_paulis) and all(
        len(c) == 1 and c[0][0] == i and c[0][1] == 1.0 for i, c in enumerate(contractions)
    ):
        return raw

    out = np.zeros(arr.shape[:-1] + (len(obs_list),), dtype=np.float64)
    for out_idx, items in enumerate(contractions):
        if len(items) == 1:
            slot, coeff = items[0]
            out[..., out_idx] = raw[..., slot] * coeff if coeff != 1.0 else raw[..., slot]
        elif items:
            slots = [s for s, _ in items]
            coeffs = np.asarray([c for _, c in items], dtype=np.float64)
            out[..., out_idx] = np.matmul(raw[..., slots], coeffs)
    return out


# Opcodes for compiled NumPy scalar/vectorized program evaluation
_OP_CONST = 0
_OP_PARAM = 1
_OP_FACTOR = 2
_OP_UNARY = 3
_OP_MUL = 4
_OP_DIV = 5
_OP_POW = 6
_OP_ADD = 7


@dataclass(frozen=True, eq=False)
class _CompiledNumpyProgram:
    registers: int
    roots: tuple[int, ...]
    instructions: tuple


@dataclass(frozen=True, eq=False)
class _LinearOutputPlan:
    used_factors: tuple[int, ...]
    const_offsets: np.ndarray
    weights: np.ndarray  # shape (len(used_factors), len(roots))
    single_output: bool


def _compile_numpy_program(program) -> _CompiledNumpyProgram:
    insts = []
    for name, target, args, dead in program.instructions:
        if name == "const":
            insts.append((_OP_CONST, target, np.float64(args[0]), None, dead))
        elif name == "param":
            insts.append((_OP_PARAM, target, args[0], None, dead))
        elif name == "factor":
            insts.append((_OP_FACTOR, target, args[0], None, dead))
        elif name in _UNARY:
            insts.append((_OP_UNARY, target, _UNARY_NP[name], args[0], dead))
        elif name == "mul":
            insts.append((_OP_MUL, target, args[0], args[1], dead))
        elif name == "div":
            insts.append((_OP_DIV, target, args[0], args[1], dead))
        elif name == "pow":
            insts.append((_OP_POW, target, args[0], args[1], dead))
        else:
            insts.append((_OP_ADD, target, args[0], args[1], dead))
    return _CompiledNumpyProgram(program.registers, tuple(program.roots), tuple(insts))


def _try_compile_linear_output(program) -> _LinearOutputPlan | None:
    """Detect whether an output contraction program is purely linear in factors."""
    if not program.roots:
        return None
    # Each register maps to (const_val: float, coeffs: dict[int, float])
    regs: list[tuple[float, dict[int, float]] | None] = [None] * program.registers
    for name, target, args, dead in program.instructions:
        if name == "const":
            regs[target] = (float(args[0]), {})
        elif name == "factor":
            regs[target] = (0.0, {int(args[0]): 1.0})
        elif name == "add":
            c0, m0 = regs[args[0]]
            c1, m1 = regs[args[1]]
            merged = dict(m0)
            for k, v in m1.items():
                nv = merged.get(k, 0.0) + v
                if nv == 0.0:
                    merged.pop(k, None)
                else:
                    merged[k] = nv
            regs[target] = (c0 + c1, merged)
        elif name == "mul":
            c0, m0 = regs[args[0]]
            c1, m1 = regs[args[1]]
            if m0 and m1:
                return None
            if not m0:
                scale = c0
                regs[target] = (
                    c0 * c1,
                    {k: v * scale for k, v in m1.items()} if scale != 0.0 else {},
                )
            else:
                scale = c1
                regs[target] = (
                    c0 * c1,
                    {k: v * scale for k, v in m0.items()} if scale != 0.0 else {},
                )
        else:
            return None
        for slot in dead:
            regs[slot] = None

    used_map: dict[int, int] = {}
    root_entries = []
    for root in program.roots:
        c_val, m_val = regs[root]
        root_entries.append((c_val, m_val))
        for f_idx in m_val:
            if f_idx not in used_map:
                used_map[f_idx] = len(used_map)

    n_factors = len(used_map)
    n_roots = len(root_entries)
    if n_factors * n_roots > 1_000_000:
        return None

    const_offsets = np.array([c for c, _ in root_entries], dtype=np.float64)
    weights = np.zeros((n_factors, n_roots), dtype=np.float64)
    for r_idx, (_, m_val) in enumerate(root_entries):
        for f_idx, coeff in m_val.items():
            weights[used_map[f_idx], r_idx] = coeff

    return _LinearOutputPlan(
        used_factors=tuple(used_map),
        const_offsets=const_offsets,
        weights=weights,
        single_output=(n_roots == 1),
    )


def _eval_compiled_numpy_program(
    compiled: _CompiledNumpyProgram, local, shape, factors=()
) -> np.ndarray:
    values = [None] * compiled.registers
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for opcode, target, a0, a1, dead in compiled.instructions:
            if opcode == _OP_CONST:
                val = a0
            elif opcode == _OP_PARAM:
                val = local[a0]
            elif opcode == _OP_FACTOR:
                val = factors[a0]
            elif opcode == _OP_UNARY:
                val = a0(values[a1])
            elif opcode == _OP_MUL:
                val = values[a0] * values[a1]
            elif opcode == _OP_ADD:
                val = values[a0] + values[a1]
            elif opcode == _OP_DIV:
                val = values[a0] / values[a1]
            else:
                val = values[a0] ** values[a1]
            values[target] = val
            for slot in dead:
                values[slot] = None

    if not shape:
        result = np.array([float(values[i]) for i in compiled.roots], dtype=np.float64)
    else:
        outputs = tuple(np.broadcast_to(values[i], shape) for i in compiled.roots)
        result = np.stack(outputs, axis=-1)
    if not np.isfinite(result).all():
        raise ValidationError("Pauli expectations exceed finite precision.")
    return result


def _eval_linear_output_numpy(linear: _LinearOutputPlan, factors, shape) -> np.ndarray:
    if not linear.used_factors:
        result = np.broadcast_to(linear.const_offsets, shape + linear.const_offsets.shape).copy()
    elif not shape:
        fvec = np.array([float(factors[f]) for f in linear.used_factors], dtype=np.float64)
        if linear.single_output:
            val = float(linear.const_offsets[0] + np.dot(fvec, linear.weights[:, 0]))
            result = np.array([val], dtype=np.float64)
        else:
            result = linear.const_offsets + np.matmul(fvec, linear.weights)
    else:
        fmat = np.stack([np.broadcast_to(factors[f], shape) for f in linear.used_factors], axis=-1)
        result = linear.const_offsets + np.matmul(fmat, linear.weights)
    if not np.isfinite(result).all():
        raise ValidationError("Pauli expectations exceed finite precision.")
    return result


@dataclass(frozen=True, eq=False)
class _UnionDensePlan:
    circuit: Circuit
    param_slots: tuple[tuple[str, int], ...]
    readout_words: tuple[str, ...]
    factor_destinations: tuple[tuple[int, ...], ...]
    bytes_per_row: int


def _build_union_dense_plan(plan: "ExpectationPlan") -> _UnionDensePlan | None:
    """Build a single shared-state union plan across overlapping dense batches when cheaper."""
    if len(plan.dense_batches) <= 1:
        return None
    dense_groups = [g for g in plan.groups if g.dense_program is not None]
    if len(dense_groups) <= 1:
        return None

    union_qubits = tuple(sorted(set().union(*(g.source_qubits for g in dense_groups))))
    union_width = len(union_qubits)
    available = plan._memory_bytes - plan._retained_bytes_per_row
    if (
        plan.max_dense_qubits is not None and union_width > plan.max_dense_qubits
    ) or union_width >= (max(0, available) // 96).bit_length():
        return None

    union_ops = tuple(sorted(set().union(*(g.source_operations for g in dense_groups))))
    src_ops = plan.circuit.operations
    max_arity = max((len(src_ops[i].qubits) for i in union_ops), default=1)
    union_gate_work = (1 << union_width) * sum(1 << len(src_ops[i].qubits) for i in union_ops)
    batches_gate_work = sum(
        (1 << b.circuit.num_qubits)
        * len(b.parameter_slots)
        * sum(1 << len(op.qubits) for op in b.circuit.operations)
        for b in plan.dense_batches
    )
    if union_gate_work >= batches_gate_work:
        return None

    op_param_slots: dict[int, tuple[int, ...]] = {}
    for g in dense_groups:
        pos_map = dict(zip(g.dense_program.names, g.program_indices, strict=True))
        for src_idx, local_op in zip(
            g.source_operations, g.dense_program.circuit.operations, strict=True
        ):
            if src_idx not in op_param_slots:
                op_param_slots[src_idx] = tuple(pos_map[p.terms[0][0]] for p in local_op.params)

    wire_map = {q: i for i, q in enumerate(union_qubits)}
    param_slots: list[tuple[str, int]] = []
    operations = []
    for src_idx in union_ops:
        op = src_ops[src_idx]
        mapped_qubits = tuple(wire_map[q] for q in op.qubits)
        slots = op_param_slots[src_idx]
        if slots:
            params = []
            for slot in slots:
                name = f"_union_angle_{len(param_slots)}"
                param_slots.append((name, slot))
                params.append(Parameter(name))
            operations.append(replace(op, qubits=mapped_qubits, params=tuple(params)))
        elif mapped_qubits != op.qubits:
            operations.append(replace(op, qubits=mapped_qubits))
        else:
            operations.append(op)

    unique_paulis: dict[str, int] = {}
    destinations: list[list[int]] = []
    for g in dense_groups:
        local_positions = tuple(wire_map[q] for q in g.source_qubits)
        for ob, factor_idx in zip(g.observables, g.factor_indices, strict=True):
            chars = ["I"] * union_width
            for pos, ch in zip(local_positions, ob.paulis, strict=True):
                if ch != "I":
                    chars[pos] = ch
            full_label = "".join(chars)
            r_idx = unique_paulis.get(full_label)
            if r_idx is None:
                r_idx = len(unique_paulis)
                unique_paulis[full_label] = r_idx
                destinations.append([factor_idx])
            else:
                destinations[r_idx].append(factor_idx)

    bytes_per_row = (
        96 * (1 << union_width)
        + 32 * (1 << (2 * max_arity))
        + 16 * len(unique_paulis)
        + 8 * len(param_slots)
    )
    if bytes_per_row > available:
        return None
    return _UnionDensePlan(
        circuit=Circuit(union_width, tuple(operations)),
        param_slots=tuple(param_slots),
        readout_words=tuple(unique_paulis),
        factor_destinations=tuple(tuple(d) for d in destinations),
        bytes_per_row=bytes_per_row,
    )


def _evaluate_dense_numpy(plan: "ExpectationPlan", coefficients, factors, ops, shape):
    """Shared-state vectorized NumPy dense evaluation for ExpectationPlan."""
    rows = max(1, math.prod(shape))
    available = plan._memory_bytes - plan._retained_bytes_per_row * rows

    cache = _get_plan_cache(plan)
    if "union_checked" not in cache:
        cache["union_checked"] = True
        cache["union_plan"] = _build_union_dense_plan(plan)

    union_plan: _UnionDensePlan | None = cache["union_plan"]
    if (
        union_plan is not None
        and _dense_mod._apply_matrix is _DEFAULT_APPLY_MATRIX
        and union_plan.bytes_per_row * rows <= available
    ):
        bindings = {name: coefficients[..., slot] for name, slot in union_plan.param_slots}
        state = _dense_mod._evolve_unitary(
            _dense_mod._initial_state(union_plan.circuit.num_qubits, shape, ops),
            union_plan.circuit.operations,
            bindings,
            union_plan.circuit.num_qubits,
            ops,
            None,
        )
        readouts = _compile_pauli_readouts(
            union_plan.circuit.num_qubits,
            union_plan.readout_words,
            table_budget_bytes=(
                0
                if _native_readouts_available(state, union_plan.circuit.num_qubits)
                else available - union_plan.bytes_per_row * rows
            ),
        )
        vals = _evaluate_paulis_from_state_numpy(state, readouts)
        for r_idx, dests in enumerate(union_plan.factor_destinations):
            val = vals[..., r_idx]
            for factor_idx in dests:
                factors[factor_idx] = val
        return

    for batch in plan.dense_batches:
        width = min(
            plan.max_dense_batch,
            max(1, int(available // (batch.working_bytes_per_lane * rows))),
        )
        packed = [{} for _ in range(0, len(batch.parameter_slots), width)]
        for route in batch.readout_routes:
            for lane, destinations in zip(route.lanes, route.factor_indices, strict=True):
                packed[lane // width].setdefault(route.readout_index, []).append(
                    (lane % width, destinations)
                )
        for start in range(0, len(batch.parameter_slots), width):
            lanes = batch.parameter_slots[start : start + width]
            if len(lanes) == 1:
                bindings = {
                    name: coefficients[..., slot]
                    for name, slot in zip(batch.names, lanes[0], strict=True)
                }
                local_shape = shape
            else:
                bindings = {
                    name: np.stack(tuple(coefficients[..., lane[column]] for lane in lanes), axis=0)
                    for column, name in enumerate(batch.names)
                }
                local_shape = (len(lanes),) + shape

            state = _dense_mod._evolve_unitary(
                _dense_mod._initial_state(batch.circuit.num_qubits, local_shape, ops),
                batch.circuit.operations,
                bindings,
                batch.circuit.num_qubits,
                ops,
                None,
            )

            # Group readouts in this pack by identical active lane subset
            lane_groups: dict[
                tuple[int, ...], list[tuple[int, list[tuple[int, tuple[int, ...]]]]]
            ] = {}
            for readout_idx, active in packed[start // width].items():
                lane_key = tuple(lane for lane, _ in active)
                lane_groups.setdefault(lane_key, []).append((readout_idx, active))

            for lane_key, items in lane_groups.items():
                single = len(lane_key) == 1
                if single and len(lanes) > 1:
                    selected = state[lane_key[0]]
                elif len(lane_key) < len(lanes):
                    selected = np.take(state, np.asarray(lane_key), axis=0)
                else:
                    selected = state

                readout_ids = tuple(r_idx for r_idx, _ in items)
                pauli_words = tuple(batch.observables[r_idx].paulis for r_idx in readout_ids)
                compiled = _compile_pauli_readouts(
                    batch.circuit.num_qubits,
                    pauli_words,
                    table_budget_bytes=(
                        0
                        if _native_readouts_available(selected, batch.circuit.num_qubits)
                        else available - batch.working_bytes_per_lane * len(lanes) * rows
                    ),
                )

                vals = _evaluate_paulis_from_state_numpy(selected, compiled)
                for pos, (_, active) in enumerate(items):
                    r_val = vals[..., pos]
                    for offset, (_, destinations) in enumerate(active):
                        val = r_val if single else r_val[offset]
                        for factor in destinations:
                            factors[factor] = val


def _failure(code, message, location="circuit"):
    return conversion_error(
        code, message, location, "Inspect the plan limits or select another exact execution method."
    )


def _program_work(nodes):
    return sum(8 if n[0] in _UNARY | {"pow", "div"} else 1 for n in nodes)


def _reference_work(circuit, outputs, limit):
    """Bound the unfactored reference, including expanded expression-tree work."""
    if circuit.num_qubits >= limit.bit_length():
        raise ResourceError("Source verification exceeds max_reference_work.")
    ops = circuit.operations
    work = (1 << circuit.num_qubits) * (
        outputs + sum(1 << len(op.qubits) for op in ops if op.name != "barrier")
    )
    memo = {}
    expressions = [circuit.global_phase, *(p for op in ops for p in op.params)]
    for root in expressions:
        pending = [(root, False)]
        while pending:
            current, ready = pending.pop()
            if id(current) in memo:
                continue
            if len(memo) + len(pending) > limit:
                raise ResourceError("Source verification exceeds max_reference_work.")
            if current.op is None:
                value = 1 + 2 * len(current.terms)
            elif not ready:
                pending.append((current, True))
                pending.extend((arg, False) for arg in reversed(current.args))
                continue
            else:
                value = min(limit + 1, 1 + sum(memo[id(arg)] for arg in current.args))
            memo[id(current)] = value
        work += memo[id(root)]
        if work > limit:
            raise ResourceError("Source verification exceeds max_reference_work.")


def _import_program(arena, nodes, roots):
    mapping = []
    for node in nodes:
        if node[0] in {"const", "param"}:
            index = arena.make(node)
        elif node[0] in _UNARY:
            index = arena.trig(node[0], mapping[node[1]])
        else:
            index = arena.binary(node[0], mapping[node[1]], mapping[node[2]])
        mapping.append(index)
    return tuple(mapping[i] for i in roots)


def _reuse_factors(nodes, roots, groups, batches, factor_count, max_nodes):
    """Intern output arithmetic again after exact quantum functions are shared."""
    aliases, coefficients = list(range(factor_count)), {}
    for group in groups:
        if group.pauli_plan is not None:
            for slot, factor in zip(group.program_indices, group.factor_indices, strict=True):
                aliases[factor] = coefficients.setdefault(slot, factor)
    for batch in batches:
        for destinations in batch.factor_maps:
            readouts = {}
            for factor, readout in destinations:
                aliases[factor] = readouts.setdefault(readout, factor)
    arena, mapping = _Arena(max_nodes), []
    arena.location = "shared_outputs"
    for node in nodes:
        if node[0] == "factor":
            index = arena.make(("factor", aliases[node[1]]))
        elif node[0] == "const":
            index = arena.make(node)
        else:
            index = arena.binary(node[0], mapping[node[1]], mapping[node[2]])
        mapping.append(index)
    nodes, roots = arena.compact(tuple(mapping[i] for i in roots))
    return nodes, roots, tuple(aliases)


def _components(circuit, indices):
    ops = circuit.operations
    parent = {}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for index in indices:
        qubits = ops[index].qubits
        for q in qubits:
            parent.setdefault(q, q)
        root = find(qubits[0])
        for q in qubits[1:]:
            parent[find(q)] = root
    wires, operations = {}, {}
    for q in sorted(parent):
        wires.setdefault(find(q), []).append(q)
    for index in indices:
        root = find(ops[index].qubits[0])
        operations.setdefault(root, []).append(index)
    return parent, tuple((tuple(wires[root]), tuple(operations[root])) for root in wires)


def _materialize(source, qubits, indices):
    return _materialize_ops(source.operations, qubits, indices)


@dataclass(frozen=True, eq=False)
class _DenseProgram:
    circuit: Circuit
    names: tuple
    nodes: tuple
    roots: tuple
    active_parameters: tuple
    construction_nodes: int


def _compile_dense(circuit, max_nodes):
    arena, names, operations = _Arena(max_nodes), {}, []
    arena.location = "parameters"
    for op in circuit.operations:
        params = []
        for angle in op.params:
            root = arena.angle(angle)
            name = names.setdefault(root, f"_planned_angle_{len(names)}")
            params.append(Parameter(name))
        operations.append(replace(op, params=tuple(params)) if params else op)
    nodes, roots = arena.compact(tuple(names))
    active = tuple(sorted({n[1] for n in nodes if n[0] == "param"}))
    return _DenseProgram(
        Circuit(circuit.num_qubits, tuple(operations)),
        tuple(names.values()),
        nodes,
        roots,
        active,
        len(arena.nodes),
    )


@dataclass(frozen=True, eq=False)
class ExecutionGroup:
    """One shared local circuit with source provenance and an exact chosen engine."""

    circuit: Circuit
    observables: tuple
    source_qubits: tuple[int, ...]
    source_operations: tuple[int, ...]
    factor_indices: tuple[int, ...]
    method: str
    estimated_work: int
    working_bytes_per_row: int
    pauli_work: int | None
    dense_work: int | None
    diagnostics: tuple
    pauli_plan: PauliPlan | None = field(repr=False)
    dense_program: _DenseProgram | None = field(repr=False)
    program_indices: tuple = ()

    @property
    def active_parameters(self):
        return (
            self.dense_program.active_parameters
            if self.pauli_plan is None
            else self.pauli_plan.active_parameters
        )

    def to_dict(self):
        return {
            "method": self.method,
            "source_qubits": list(self.source_qubits),
            "source_operations": list(self.source_operations),
            "factor_indices": list(self.factor_indices),
            "readouts": [p.paulis for p in self.observables],
            "resources": asdict(circuit_stats(self.circuit)),
            "estimated_work": self.estimated_work,
            "working_bytes_per_row": self.working_bytes_per_row,
            "candidate_work": {"pauli": self.pauli_work, "statevector": self.dense_work},
            "coefficient_slots": list(self.program_indices),
            "diagnostics": [asdict(d) for d in self.diagnostics],
        }


@dataclass(frozen=True)
class ExpectationCheck:
    """Numerical equivalence result for one concrete binding, without model values."""

    matched: bool
    reference_backend: str
    max_absolute_error: float
    mismatched_outputs: tuple[int, ...]
    atol: float
    rtol: float

    def to_dict(self):
        return {"scope": "declared_expectations_at_bindings", **asdict(self)}

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


@dataclass
class _Draft:
    qubits: tuple
    indices: tuple
    circuit: Circuit
    readouts: dict = field(default_factory=dict)


class _Builder:
    def __init__(self, plan):
        self.plan, self.work = plan, 0
        self.drafts, self.factors, self.queries = {}, 0, {}
        self.arena = _Arena(plan.max_nodes)
        self.arena.location = "outputs"
        self.charge(len(plan.circuit.operations))
        self._analysis = analyze_circuit(plan.circuit)
        self.charge(sum(self._analysis.op_arity))
        self._support_cache = {}

    def charge(self, amount):
        if amount > self.plan.max_planning_work - self.work:
            raise _failure("EXPECTATION_PLANNING_LIMIT", "Planning exceeds max_planning_work.")
        self.work += amount

    def _query_components(self, sites):
        analysis = self._analysis
        positions = analysis.wire_positions
        sparse = isinstance(positions, Mapping)
        active = set() if sparse else 0
        for q, p in sites:
            if p == "I":
                continue
            touched = q in positions if sparse else bool(positions[q])
            if not touched:
                if p != "Z":
                    return None
            elif sparse:
                active.add(q)
            else:
                active |= 1 << q
        if not active:
            return ()
        support = frozenset(active) if sparse else active
        if support in self._support_cache:
            return self._support_cache[support]
        if sparse:
            indices = tuple(_backward_cone(analysis.operations, active, positions))[::-1]
        else:
            indices = _indexed_backward_cone(analysis, active)
        self.charge(len(indices) + sum(analysis.op_arity[i] for i in indices))
        if sparse:
            _, components = _components(self.plan.circuit, indices)
        else:
            _, components = _components_fast(analysis.op_qubits, indices, analysis.num_qubits)
        self._support_cache[support] = components
        return components

    def query(self, term):
        sparse = isinstance(term, SparsePauliString)
        label = term.sites if sparse else term.paulis
        cached_query = self.queries.get(label)
        if cached_query is not None:
            return cached_query
        self.charge(len(label))
        components = self._query_components(label if sparse else enumerate(label))
        if components is None:
            self.queries[label] = self.arena.zero
            return self.arena.zero

        values = []
        src_ops = self._analysis.operations
        sites = dict(label) if sparse else None
        for qubits, operations in components:
            self.charge(len(qubits))
            local = (
                "".join(sites.get(q, "I") for q in qubits)
                if sparse
                else "".join(label[q] for q in qubits)
            )
            if set(local) == {"I"}:
                continue
            key = qubits, operations
            draft = self.drafts.get(key)
            if draft is None:
                if len(self.drafts) >= self.plan.max_groups:
                    raise _failure("EXPECTATION_GROUP_LIMIT", "Planning exceeds max_groups.")
                self.charge(len(qubits) + len(operations))
                draft = _Draft(qubits, operations, _materialize_ops(src_ops, qubits, operations))
                self.drafts[key] = draft
            factor_id = draft.readouts.get(local)
            if factor_id is None:
                factor_id = self.factors
                draft.readouts[local] = factor_id
                self.factors += 1
            values.append(self.arena.make(("factor", factor_id)))

        while len(values) > 1:
            values = [
                self.arena.binary("mul", values[i], values[i + 1])
                for i in range(0, len(values) - 1, 2)
            ] + (values[-1:] if len(values) % 2 else [])
        result = values[0] if values else self.arena.one
        self.queries[label] = result
        return result

    def outputs(self, values):
        if isinstance(values, (str, bytes, Mapping, Set)):
            raise ValidationError("Planned observables require an ordered iterable.")
        try:
            iterator = iter(values)
        except TypeError as exc:
            raise ValidationError("Planned observables require an ordered iterable.") from exc
        observables, roots, count = [], [], 0
        width = self.plan.circuit.num_qubits
        max_nodes = self.plan.max_nodes
        for ob in iterator:
            if len(observables) >= max_nodes:
                raise _failure("EXPECTATION_NODE_LIMIT", "Output count exceeds max_nodes.")
            observables.append(ob)
            terms = []
            for term in _pauli_terms(ob):
                count += 1
                if count > max_nodes:
                    raise _failure("EXPECTATION_NODE_LIMIT", "Source term count exceeds max_nodes.")
                if (
                    not isinstance(term, (PauliString, SparsePauliString))
                    or (len(term.paulis) if isinstance(term, PauliString) else term.num_qubits)
                    != width
                ):
                    raise ValidationError("Planned observable width must match the circuit.")
                if term.coefficient:
                    value = self.arena.binary(
                        "mul", self.arena.const(term.coefficient), self.query(term)
                    )
                    terms.append(value)
            roots.append(self.arena.total(terms))
        if not observables:
            raise ValidationError("Expectation planning requires observables.")
        nodes, roots = self.arena.compact(roots)
        return tuple(observables), nodes, roots

    def select(self, draft, reserve):
        plan, circuit = self.plan, draft.circuit
        readouts = tuple(PauliString(p) for p in draft.readouts)
        notes, dense_work, dense_bytes, dense_program = [], None, None, None
        available = plan._memory_bytes - reserve
        width = circuit.num_qubits

        # Single pass over draft circuit operations for arity, weight sum, and opaque detection
        draft_ops = circuit.operations
        n_draft_ops = len(draft_ops)
        local = 1
        gate_weight_sum = 0
        opaque = None
        for i, op in enumerate(draft_ops):
            arity = len(op.qubits)
            if arity > local:
                local = arity
            gate_weight_sum += 1 << arity
            if opaque is None and op.name == "unitary" and arity > 1:
                opaque = i

        avail_bits = max(0, available).bit_length()
        if (
            (plan.max_dense_qubits is None or width <= plan.max_dense_qubits)
            and width + 6 < avail_bits
            and 2 * local + 5 < avail_bits
        ):
            dense_bytes = 64 * (1 << width) + 32 * (1 << (2 * local))
            if dense_bytes <= available:
                remaining = plan.max_planning_work - self.work
                allowance = min(plan.max_nodes, max(0, remaining - 2 * n_draft_ops))
                if allowance >= 2:
                    try:
                        dense_program = _compile_dense(circuit, allowance)
                    except ConversionError as exc:
                        self.charge(2 * n_draft_ops + allowance)
                        notes.extend(
                            replace(d, code="DENSE_PARAMETER_LIMIT", severity="info")
                            for d in exc.diagnostics
                        )
                    else:
                        self.charge(2 * n_draft_ops + dense_program.construction_nodes)
                        dense_bytes += 8 * (len(dense_program.nodes) + len(dense_program.roots) + 8)
                        if dense_bytes <= available:
                            dense_work = 2 * (1 << width) * (
                                len(readouts) + gate_weight_sum
                            ) + _program_work(dense_program.nodes)
                        else:
                            notes.append(
                                Diagnostic(
                                    "DENSE_WORKING_LIMIT",
                                    "Prepared angle arrays exceed the memory budget.",
                                    severity="info",
                                )
                            )
                else:
                    notes.append(
                        Diagnostic(
                            "DENSE_SEARCH_LIMIT",
                            "Remaining planning work cannot fund dense parameter preparation.",
                            severity="info",
                        )
                    )
            else:
                notes.append(
                    Diagnostic(
                        "DENSE_WORKING_LIMIT",
                        "Local dense working arrays exceed the memory budget.",
                        severity="info",
                    )
                )
        else:
            notes.append(
                Diagnostic(
                    "DENSE_WIDTH_LIMIT",
                    "Local circuit exceeds the explicit dense-width or working-memory budget.",
                    severity="info",
                )
            )
        candidate, pauli_work = None, None
        remaining = plan.max_planning_work - self.work
        fixed = 3 * n_draft_ops + len(readouts)
        allowance = max(0, remaining - fixed)
        work_limit = min(plan.max_work, allowance // 2)
        node_limit = min(plan.max_nodes, allowance - work_limit)
        if opaque is not None:
            self.charge(n_draft_ops)
            notes.append(
                Diagnostic(
                    "DECOMPOSITION_UNAVAILABLE",
                    "Pauli execution requires unavailable multi-qubit matrix lowering.",
                    f"operations[{opaque}]",
                    severity="info",
                )
            )
        elif work_limit >= 1 and node_limit >= 2:
            try:
                candidate = PauliPlan(
                    circuit,
                    readouts,
                    max_terms=plan.max_terms,
                    max_nodes=node_limit,
                    max_work=work_limit,
                    max_operations=plan.max_operations,
                    max_memory_mb=plan.max_memory_mb,
                )
            except ConversionError as exc:
                self.charge(fixed + work_limit + node_limit)
                notes.extend(replace(d, severity="info") for d in exc.diagnostics)
            else:
                self.charge(fixed + candidate.propagation_work + candidate.construction_nodes)
                if (len(candidate._nodes) + 8) * 8 <= available:
                    pauli_work = _program_work(candidate._nodes)
                else:
                    notes.append(
                        Diagnostic(
                            "PAULI_WORKING_LIMIT",
                            "Local Pauli arithmetic exceeds the memory budget.",
                            severity="info",
                        )
                    )
        else:
            notes.append(
                Diagnostic(
                    "PAULI_SEARCH_LIMIT",
                    "Remaining planning work cannot fund another Pauli candidate.",
                    severity="info",
                )
            )
        if pauli_work is None and dense_work is None:
            raise ConversionError(
                (
                    Diagnostic(
                        "NO_EXACT_EXECUTION",
                        "No exact local execution method fits the configured limits.",
                        hint="Inspect candidate diagnostics and adjust explicit limits.",
                    ),
                    *notes,
                )
            )
        use_pauli = pauli_work is not None and (dense_work is None or pauli_work <= dense_work)
        return ExecutionGroup(
            circuit,
            readouts,
            draft.qubits,
            draft.indices,
            tuple(draft.readouts.values()),
            "pauli" if use_pauli else "statevector",
            pauli_work if use_pauli else dense_work,
            (len(candidate._nodes) + 8) * 8 if use_pauli else dense_bytes,
            pauli_work,
            dense_work,
            tuple(notes),
            candidate if use_pauli else None,
            None if use_pauli else dense_program,
        )


@dataclass(frozen=True, eq=False)
class ExpectationPlan:
    """Factor declared expectations, share local queries, select bounded exact engines.

    Equivalence covers the declared readouts from the all-zero initial state.
    Selection uses a deterministic static scalar-work heuristic, not a runtime
    speed guarantee. No bindings, states or framework tensors are retained.
    Pauli limits apply per candidate; max_planning_work bounds aggregate search,
    charging failed candidates their reserved allowance. Source exports remain
    full programs. Channels, measurements and feedback are rejected explicitly.
    """

    circuit: Circuit
    observables: tuple
    max_groups: int = 256
    max_dense_qubits: int | None = None
    max_planning_work: int = 10_000_000
    max_terms: int = 4096
    max_nodes: int = 10_000
    max_work: int = 100_000
    max_operations: int = 100_000
    max_memory_mb: float | None = None
    max_dense_batch: int = 32
    groups: tuple = field(init=False)
    dense_batches: tuple = field(init=False)
    active_parameters: tuple = field(init=False)
    planning_work: int = field(init=False)
    factor_count: int = field(init=False)
    factor_aliases: tuple = field(init=False)
    working_bytes_per_row: int = field(init=False)
    _nodes: tuple = field(init=False, repr=False)
    _roots: tuple = field(init=False, repr=False)
    _coefficient_nodes: tuple = field(init=False, repr=False)
    _coefficient_roots: tuple = field(init=False, repr=False)
    _coefficient_program: object = field(init=False, repr=False)
    _output_program: object = field(init=False, repr=False)
    _source_parameters: frozenset = field(init=False, repr=False)
    _domain_expressions: tuple = field(init=False, repr=False, default=())
    _retained_bytes_per_row: int = field(init=False, repr=False)
    _memory_bytes: int = field(init=False, repr=False)
    _inactive_parameters: tuple = field(init=False, repr=False, default=())
    _pauli_factor_assignments: tuple = field(init=False, repr=False, default=())

    def __post_init__(self):
        for name in (
            "max_groups",
            "max_dense_qubits",
            "max_planning_work",
            "max_terms",
            "max_nodes",
            "max_work",
            "max_operations",
            "max_dense_batch",
        ):
            minimum = 0 if name == "max_dense_qubits" else 2 if name == "max_nodes" else 1
            if name == "max_dense_qubits" and getattr(self, name) is None:
                continue
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        budget = memory_budget(self.max_memory_mb)
        if budget <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        object.__setattr__(self, "max_memory_mb", budget)
        numerator, denominator = budget.as_integer_ratio()
        object.__setattr__(self, "_memory_bytes", numerator * 2**20 // denominator)
        _check_circuit_limits(self.circuit, max_operations=self.max_operations)
        if self.circuit.has_effects:
            raise _failure(
                "EXPECTATION_EFFECTS_UNSUPPORTED",
                "Planned execution requires a unitary circuit without effects.",
            )
        builder = _Builder(self)
        try:
            obs, nodes, roots = builder.outputs(self.observables)
        except ConversionError as exc:
            if any(d.code == "PAULI_NODE_LIMIT" for d in exc.diagnostics):
                raise ConversionError(
                    tuple(replace(d, code="EXPECTATION_NODE_LIMIT") for d in exc.diagnostics)
                ) from exc
            raise
        reserve = 8 * (len(nodes) + builder.factors + 8)
        if reserve > self._memory_bytes:
            raise _failure(
                "EXPECTATION_WORKING_LIMIT", "Readout contraction arrays exceed the memory budget."
            )
        selected = tuple(builder.select(draft, reserve) for draft in builder.drafts.values())
        shared, slots, groups = _Arena(self.max_nodes), {}, []
        shared.location = "shared_coefficients"
        for group in selected:
            program = group.pauli_plan if group.pauli_plan is not None else group.dense_program
            source_nodes = program._nodes if group.pauli_plan is not None else program.nodes
            source_roots = program._roots if group.pauli_plan is not None else program.roots
            builder.charge(len(source_nodes))
            try:
                imported = _import_program(shared, source_nodes, source_roots)
            except ConversionError as exc:
                raise ConversionError(
                    tuple(replace(d, code="EXPECTATION_NODE_LIMIT") for d in exc.diagnostics)
                ) from exc
            indices = tuple(slots.setdefault(root, len(slots)) for root in imported)
            groups.append(replace(group, program_indices=indices))
        coefficient_nodes, coefficient_roots = shared.compact(tuple(slots))
        groups = tuple(groups)
        dense_batches = _schedule_dense(groups, builder.charge)
        builder.charge(len(nodes) + builder.factors)
        nodes, roots, factor_aliases = _reuse_factors(
            nodes, roots, groups, dense_batches, builder.factors, self.max_nodes
        )
        coefficient_program = lower_program(coefficient_nodes, coefficient_roots)
        output_program = lower_program(nodes, roots)
        reserve = 8 * (output_program.registers + builder.factors + 8)
        retained = reserve + 8 * (
            coefficient_program.registers + len(coefficient_roots) + len(self.circuit.parameters)
        )
        required = retained + max(
            (batch.working_bytes_per_lane for batch in dense_batches), default=0
        )
        if required > self._memory_bytes:
            raise _failure(
                "EXPECTATION_WORKING_LIMIT",
                "Shared coefficient and local arrays exceed the memory budget.",
            )
        active = tuple(sorted(set().union(*(g.active_parameters for g in groups))))
        source_params = frozenset(self.circuit.parameters)
        inactive = tuple(sorted(source_params - set(active)))
        pauli_assignments = tuple(
            (factor, slot)
            for group in groups
            if group.pauli_plan is not None
            for slot, factor in zip(group.program_indices, group.factor_indices, strict=True)
        )
        for name, value in (
            ("observables", obs),
            ("groups", groups),
            ("dense_batches", dense_batches),
            ("active_parameters", active),
            ("planning_work", builder.work),
            ("factor_count", builder.factors),
            ("factor_aliases", factor_aliases),
            ("working_bytes_per_row", required),
            ("_nodes", nodes),
            ("_roots", roots),
            ("_coefficient_nodes", coefficient_nodes),
            ("_coefficient_roots", coefficient_roots),
            ("_coefficient_program", coefficient_program),
            ("_output_program", output_program),
            ("_source_parameters", source_params),
            ("_domain_expressions", _domain_expressions(self.circuit)),
            ("_retained_bytes_per_row", retained),
            ("_inactive_parameters", inactive),
            ("_pauli_factor_assignments", pauli_assignments),
        ):
            object.__setattr__(self, name, value)

    @property
    def diagnostics(self):
        return (
            Diagnostic(
                "DECLARED_EXPECTATIONS_ONLY",
                "Factorization preserves declared expectations from the all-zero initial "
                "state; full-program conversion retains the source IR.",
                severity="info",
            ),
            Diagnostic(
                "EXACT_EXECUTION_PORTFOLIO",
                f"Shared {self.factor_count} local readouts across {len(self.groups)} "
                "source circuits; equal dense functions reuse execution and matching "
                "templates pack parameter lanes.",
                severity="info",
            ),
            Diagnostic(
                "STATIC_COST_SELECTION",
                "Engine selection compares estimated scalar work; runtime speed depends "
                "on backend and batch shape.",
                severity="info",
            ),
        )

    def to_dict(self):
        return {
            "semantics": "declared_expectations",
            "initial_state": "all_zero",
            "source_resources": asdict(circuit_stats(self.circuit)),
            "cost_model": "static_scalar_work",
            "estimated_work": _program_work(self._coefficient_nodes)
            + len(self._nodes)
            + sum(batch.estimated_work for batch in self.dense_batches),
            "planning_work": self.planning_work,
            "working_bytes_per_row": self.working_bytes_per_row,
            "factor_count": self.factor_count,
            "unique_factors": len(set(self.factor_aliases)),
            "factor_aliases": list(self.factor_aliases),
            "contraction_nodes": len(self._nodes),
            "shared_coefficient_nodes": len(self._coefficient_nodes),
            "shared_coefficient_outputs": len(self._coefficient_roots),
            "coefficient_live_registers": self._coefficient_program.registers,
            "contraction_live_registers": self._output_program.registers,
            "active_parameters": list(self.active_parameters),
            "removed_parameters": list(self._inactive_parameters),
            "groups": [g.to_dict() for g in self.groups],
            "dense_batches": [batch.to_dict() for batch in self.dense_batches],
            "dense_unique_lanes": sum(len(b.parameter_slots) for b in self.dense_batches),
            "limits": {
                n: getattr(self, n)
                for n in (
                    "max_groups",
                    "max_dense_qubits",
                    "max_planning_work",
                    "max_terms",
                    "max_nodes",
                    "max_work",
                    "max_operations",
                    "max_memory_mb",
                    "max_dense_batch",
                )
            },
            "diagnostics": [asdict(d) for d in self.diagnostics],
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def evaluate(self, bindings=None, *, backend="numpy", like=None, batch_shape=None):
        """Evaluate exact local factors and a division-free real contraction DAG.

        The working budget includes retained factor arrays, contraction values
        and the largest local primal workspace. Caller data, requested outputs
        and framework autodiff retention are excluded. Batch chunks can be set
        on native layers; public calls reject batches exceeding this budget.
        """
        ops, local, shape = _prepare_bindings(
            bindings, backend, like, batch_shape, self._source_parameters, self.active_parameters
        )
        if self.working_bytes_per_row * max(1, math.prod(shape)) > self._memory_bytes:
            raise ResourceError(
                "Planned expectation working arrays exceed max_memory_mb; "
                "reduce the batch or use batch_chunk_size."
            )
        factors = [None] * self.factor_count
        use_fast_np = ops.backend == "numpy" and _evaluate_program is _DEFAULT_EVALUATE_PROGRAM
        eval_cache = _get_plan_cache(self) if use_fast_np else None

        if self._coefficient_roots:
            if use_fast_np:
                coeff_prog = eval_cache.get("coeff_prog")
                if coeff_prog is None:
                    coeff_prog = _compile_numpy_program(self._coefficient_program)
                    eval_cache["coeff_prog"] = coeff_prog
                coefficients = _eval_compiled_numpy_program(coeff_prog, local, shape)
            else:
                coefficients = _evaluate_program(
                    self._coefficient_nodes,
                    self._coefficient_roots,
                    local,
                    ops,
                    shape,
                    program=self._coefficient_program,
                )
        else:
            coefficients = None

        for factor, slot in self._pauli_factor_assignments:
            factors[factor] = coefficients[..., slot]

        if self.dense_batches:
            if (
                ops.backend == "numpy"
                and _dense_mod._expectation_from_state is _DEFAULT_EXPECTATION_FROM_STATE
            ):
                _evaluate_dense_numpy(self, coefficients, factors, ops, shape)
            else:
                _evaluate_dense(self, coefficients, factors, ops, shape)

        if use_fast_np:
            if "out_linear_checked" not in eval_cache:
                eval_cache["out_linear_checked"] = True
                eval_cache["out_linear"] = _try_compile_linear_output(self._output_program)
            out_linear = eval_cache["out_linear"]
            if out_linear is not None:
                result = _eval_linear_output_numpy(out_linear, factors, shape)
            else:
                out_prog = eval_cache.get("out_prog")
                if out_prog is None:
                    out_prog = _compile_numpy_program(self._output_program)
                    eval_cache["out_prog"] = out_prog
                result = _eval_compiled_numpy_program(out_prog, local, shape, factors)
        else:
            result = _evaluate_program(
                self._nodes, self._roots, local, ops, shape, factors, program=self._output_program
            )

        if self._inactive_parameters:
            present_inactive = [name for name in self._inactive_parameters if name in local]
            if present_inactive:
                zero = ops.xp.broadcast_to(ops.array(0, real_value=True), shape)
                for name in present_inactive:
                    zero = zero + (ops.xp.broadcast_to(local[name], shape) * 0) ** 2
                result = ops.check(
                    result + zero[..., None],
                    ops.xp.isfinite(zero)[..., None],
                    "Bindings must be finite real scalars or arrays.",
                )
        if self._domain_expressions:
            result = result + _domain_marker(self._domain_expressions, local, ops, shape)[..., None]
        return result

    def verify(
        self,
        bindings=None,
        *,
        reference_backend="numpy",
        atol=1e-10,
        rtol=1e-10,
        max_reference_qubits=None,
        max_reference_work=10_000_000,
    ):
        """Check one scalar binding against bounded, unfactored input IR execution.

        Reference engines are NumPy, Qiskit, Cirq and PennyLane. Full source
        bindings are required, including eliminated parameters. This reports
        numerical agreement at the supplied point, retaining no model values.
        """
        from .dense import expectations

        if not isinstance(reference_backend, str) or reference_backend not in {
            "numpy",
            "qiskit",
            "cirq",
            "pennylane",
        }:
            raise ValidationError("Unknown reference verification backend.")
        limit = (
            None
            if max_reference_qubits is None
            else integer(max_reference_qubits, "max_reference_qubits", 1)
        )
        if limit is not None and self.circuit.num_qubits > limit:
            raise ResourceError("Source verification exceeds max_reference_qubits.")
        readout_work = self.circuit.num_qubits * sum(
            len(_pauli_terms(ob)) for ob in self.observables
        )
        _reference_work(
            self.circuit, readout_work, integer(max_reference_work, "max_reference_work", 1)
        )
        atol, rtol = real(atol), real(rtol)
        if min(atol, rtol) < 0:
            raise ValidationError("Verification tolerances must be nonnegative.")
        bindings = {} if bindings is None else bindings
        if not isinstance(bindings, Mapping) or set(bindings) != self._source_parameters:
            raise ValidationError("Verification requires all source parameter bindings.")
        values = {name: real(value) for name, value in bindings.items()}
        expected = expectations(
            self.circuit,
            self.observables,
            values,
            backend=reference_backend,
            max_qubits=limit,
            max_memory_mb=self.max_memory_mb,
        )
        actual = self.evaluate(values)
        errors = np.abs(actual - expected)
        mismatches = tuple(
            int(i) for i in np.flatnonzero(~np.isclose(actual, expected, atol=atol, rtol=rtol))
        )
        return ExpectationCheck(
            not mismatches, reference_backend, float(errors.max()), mismatches, atol, rtol
        )
