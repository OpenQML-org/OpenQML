"""High-performance batched statevector simulator with buffer reuse and C99/fusion acceleration."""

from __future__ import annotations

import math
import operator
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..autodiff._common import _names, _observables, _real_array
from ..autodiff.adjoint import _costate, _derivative_matrix
from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _masks,
    _pauli_terms,
)
from ._device_ops import matrix_cotangent
from ._fusion import (
    FixedMatrix,
    FusedGateBlock,
    _fusion_width_for_bytes,
    embed_numpy_nd,
    fuse_circuit_gates,
)
from .dense import (
    _apply_numpy,
    _numpy_gate_matrix,
    _numpy_parity,
    _numpy_pauli_expectation,
    _TensorOps,
)
from .distributed_state import _require_unitary_circuit

try:
    from . import _cpu_kernels
except ImportError:  # pragma: no cover - optional C extension
    _cpu_kernels = None

_MAX_CACHE_ENTRIES = 256
_MAX_PREFIX_CACHE_BYTES = 64 * 1024 * 1024
_MAX_PREFIX_ENTRY_BYTES = 4 * 1024 * 1024
_MAX_OBS_PLAN_TABLE_BYTES = 16 * 1024 * 1024


def _as_c128_contig(arr: np.ndarray) -> np.ndarray:
    """Fast-path contiguous complex128 view without copying when already contiguous."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.complex128 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.complex128)


def _as_f64_contig(arr: np.ndarray) -> np.ndarray:
    """Fast-path contiguous float64 view without copying when already contiguous."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    # ascontiguousarray would promote a 0-D non-float64 input to length one.
    return np.asarray(arr, dtype=np.float64, order="C")


@dataclass(frozen=True)
class HPCBatchConfig:
    """Configuration for HPCBatchSimulator."""

    max_fused_qubits: int = 3
    use_cpu_kernels: bool = True
    reuse_buffers: bool = True
    enable_diagonal_fusion: bool = True
    chunk_size: int | None = None
    max_qubits: int | None = None
    max_memory_mb: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_fused_qubits", integer(self.max_fused_qubits, "max_fused_qubits", 1)
        )
        if not isinstance(self.use_cpu_kernels, bool):
            raise ValidationError("use_cpu_kernels must be a bool.")
        if not isinstance(self.reuse_buffers, bool):
            raise ValidationError("reuse_buffers must be a bool.")
        if not isinstance(self.enable_diagonal_fusion, bool):
            raise ValidationError("enable_diagonal_fusion must be a bool.")
        if self.chunk_size is not None and (
            not isinstance(self.chunk_size, int)
            or isinstance(self.chunk_size, bool)
            or self.chunk_size < 1
        ):
            raise ValidationError("chunk_size must be a positive integer or None.")
        if self.max_qubits is not None and (
            not isinstance(self.max_qubits, int)
            or isinstance(self.max_qubits, bool)
            or self.max_qubits < 1
        ):
            raise ValidationError("max_qubits must be >= 1 or None.")


@dataclass(frozen=True)
class HPCBenchmarkReport:
    """Throughput and FLOPs benchmark report for HPCBatchSimulator."""

    elapsed_ms: float
    throughput_circuits_per_sec: float
    gflops_est: float
    backend: str
    batch_size: int = 0
    num_qubits: int = 0
    fused_blocks: int = 0


@dataclass(frozen=True)
class HPCProfileReport:
    """Fusion and working-set resource profile for HPCBatchSimulator."""

    fused_blocks: int
    estimated_flops: float
    working_set_bytes: int
    original_gates: int = 0
    diagonal_blocks: int = 0
    num_qubits: int = 0


@dataclass(frozen=True)
class _FlipGroup:
    """Compiled contraction plan for non-diagonal Pauli words sharing a flip bitmask."""

    idx_a: np.ndarray
    idx_b: np.ndarray
    cols_re: np.ndarray | None
    weights_re: np.ndarray | None
    cols_im: np.ndarray | None
    weights_im: np.ndarray | None


@dataclass(frozen=True)
class _Strided1QSpec:
    """Zero-copy strided contraction spec for single-qubit X/Y Pauli terms."""

    wire: int
    x_cols: np.ndarray | None
    x_weights: np.ndarray | None
    y_cols: np.ndarray | None
    y_weights: np.ndarray | None


@dataclass(frozen=True)
class _Strided2QSpec:
    """Zero-copy strided contraction spec for two-qubit XX/YY/XY/YX Pauli terms."""

    q0: int
    q1: int
    xx_cols: np.ndarray | None
    xx_weights: np.ndarray | None
    yy_cols: np.ndarray | None
    yy_weights: np.ndarray | None
    xy_cols: np.ndarray | None
    xy_weights: np.ndarray | None
    yx_cols: np.ndarray | None
    yx_weights: np.ndarray | None


@dataclass(frozen=True)
class _ObservablePlan:
    """Pre-compiled multi-observable evaluation plan."""

    single: bool
    num_obs: int
    z_words: tuple[str, ...]
    z_entries: tuple[tuple[int, int, float], ...]
    z_masks: np.ndarray | None
    z_weights: np.ndarray | None
    z_diag_matrix: np.ndarray | None
    z_diag_cols: np.ndarray | None
    xyz_words: tuple[str, ...]
    xyz_entries: tuple[tuple[int, int, float], ...]
    xyz_flips: np.ndarray | None
    xyz_signs: np.ndarray | None
    xyz_y_cnts: np.ndarray | None
    xyz_weights: np.ndarray | None
    xyz_strided_1q: tuple[_Strided1QSpec, ...]
    xyz_strided_2q: tuple[_Strided2QSpec, ...]
    xyz_flip_groups: tuple[_FlipGroup, ...] | None
    xyz_fallback_indices: tuple[int, ...]


def _obs_cache_key(ob: object):
    """Build a hashable cache key for a supported observable object."""
    if isinstance(ob, PauliString):
        return ("PS", ob.paulis, float(ob.coefficient))
    if isinstance(ob, SparsePauliString):
        return ("SPS", ob.num_qubits, ob.sites, float(ob.coefficient))
    if isinstance(ob, Hamiltonian):
        return ("H", tuple((t.paulis, float(t.coefficient)) for t in ob.terms))
    if isinstance(ob, SparseHamiltonian):
        return (
            "SH",
            ob.num_qubits,
            tuple((t.sites, float(t.coefficient)) for t in ob.terms),
        )
    return None


def _normalize_bindings_batch(
    circuit: Circuit,
    bindings_list: Sequence[Mapping[str, object]] | Mapping[str, object] | None,
) -> tuple[int, dict[str, np.ndarray]]:
    param_names = sorted(circuit.parameters)
    num_params = len(param_names)
    expected_names = set(param_names)

    if isinstance(bindings_list, Mapping):
        extra = set(bindings_list.keys()) - expected_names
        if extra:
            raise ValidationError(f"Unexpected parameter(s) {sorted(extra)!r} in bindings mapping.")
        missing = expected_names - set(bindings_list.keys())
        if missing:
            raise ValidationError(f"Missing parameter(s) {sorted(missing)!r} in bindings mapping.")
        if not param_names:
            return 1, {}
        raw_cols: dict[str, np.ndarray] = {}
        batch_size: int | None = None
        for name in param_names:
            val = bindings_list[name]
            if isinstance(val, (bool, str, bytes)):
                raise ValidationError(
                    f"Parameter {name!r} must be a real numeric scalar or 1D sequence."
                )
            arr = np.asarray(val)
            if arr.dtype.kind not in "iuf":
                raise ValidationError(
                    f"Parameter {name!r} must contain real numeric values; got dtype {arr.dtype}."
                )
            arr_f64 = _as_f64_contig(arr)
            if arr_f64.ndim > 1:
                raise ValidationError(
                    f"Parameter {name!r} must be a scalar or 1D array; got shape {arr_f64.shape}."
                )
            if not np.all(np.isfinite(arr_f64)):
                raise ValidationError(f"Parameter {name!r} values must be finite.")
            if arr_f64.ndim == 1:
                if batch_size is None:
                    batch_size = int(arr_f64.shape[0])
                elif int(arr_f64.shape[0]) != batch_size:
                    raise ValidationError(
                        f"Parameter {name!r} length {arr_f64.shape[0]} does not match "
                        f"batch size {batch_size}."
                    )
            raw_cols[name] = arr_f64
        resolved_batch = 1 if batch_size is None else batch_size
        columns: dict[str, np.ndarray] = {}
        for name, arr_f64 in raw_cols.items():
            if arr_f64.ndim == 0:
                columns[name] = np.full((resolved_batch,), float(arr_f64), dtype=np.float64)
            else:
                columns[name] = arr_f64
        return resolved_batch, columns

    if bindings_list is None:
        rows: Sequence[Mapping[str, object]] = [{}]
    else:
        if isinstance(bindings_list, (str, bytes)):
            raise ValidationError("bindings_list must be a sequence of parameter mappings.")
        rows = bindings_list if isinstance(bindings_list, (list, tuple)) else list(bindings_list)
    batch_size = len(rows)
    if batch_size == 0:
        return 0, {name: np.empty((0,), dtype=np.float64) for name in param_names}

    if num_params == 0:
        for idx, row in enumerate(rows):
            if type(row) is dict and not row:
                continue
            if not isinstance(row, Mapping):
                raise ValidationError(f"bindings_list[{idx}] must be a mapping.")
            if len(row) != 0:
                extra = set(row.keys()) - expected_names
                if extra:
                    raise ValidationError(
                        f"Unexpected parameter(s) {sorted(extra)!r} in bindings_list[{idx}]."
                    )
        return batch_size, {}

    # Fast path for homogeneous dict rows containing real Python float/int scalars
    fast_ok = True
    if num_params == 1:
        p0 = param_names[0]
        vals_1d: list[float] = []
        for row in rows:
            if type(row) is not dict or len(row) != 1:
                fast_ok = False
                break
            try:
                v = row[p0]
            except KeyError:
                fast_ok = False
                break
            tv = type(v)
            if tv is float or tv is int:
                vals_1d.append(float(v))
            else:
                fast_ok = False
                break
        if fast_ok:
            arr = np.asarray(vals_1d, dtype=np.float64)
            if np.isfinite(arr).all():
                return batch_size, {p0: arr}
    else:
        getter = operator.itemgetter(*param_names)
        extracted: list[tuple] = []
        for row in rows:
            if type(row) is not dict or len(row) != num_params:
                fast_ok = False
                break
            try:
                tup = getter(row)
            except KeyError:
                fast_ok = False
                break
            for v in tup:
                tv = type(v)
                if tv is not float and tv is not int:
                    fast_ok = False
                    break
            if not fast_ok:
                break
            extracted.append(tup)
        if fast_ok:
            mat = np.asarray(extracted, dtype=np.float64)
            if np.isfinite(mat).all():
                mat_t = np.ascontiguousarray(mat.T)
                return batch_size, {name: mat_t[i] for i, name in enumerate(param_names)}

    columns = {name: np.empty((batch_size,), dtype=np.float64) for name in param_names}
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValidationError(f"bindings_list[{idx}] must be a mapping.")
        row_len = len(row)
        if row_len != num_params:
            extra = set(row.keys()) - expected_names
            if extra:
                raise ValidationError(
                    f"Unexpected parameter(s) {sorted(extra)!r} in bindings_list[{idx}]."
                )
        for name in param_names:
            if name not in row:
                if row_len >= num_params:
                    extra = set(row.keys()) - expected_names
                    if extra:
                        raise ValidationError(
                            f"Unexpected parameter(s) {sorted(extra)!r} in bindings_list[{idx}]."
                        )
                raise ValidationError(f"Missing parameter {name!r} in bindings_list[{idx}].")
            val = row[name]
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise ValidationError(
                    f"Parameter {name!r} at bindings_list[{idx}] must be a real scalar."
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValidationError(f"Parameter {name!r} at bindings_list[{idx}] must be finite.")
            columns[name][idx] = fval

    return batch_size, columns


def _left_apply_local_1q(
    combined: np.ndarray,
    gate: np.ndarray,
    local_wire: int,
    block_k: int,
) -> np.ndarray:
    """Compute embed(gate, local_wire, block_k) @ combined without building a full 2^k matrix."""
    dim_k = 1 << block_k
    left = 1 << local_wire
    right_cols = (1 << (block_k - 1 - local_wire)) * dim_k

    c_batch = combined.shape[:-2]
    g_batch = gate.shape[:-2]
    out_batch = g_batch if g_batch else c_batch

    view = combined.reshape(c_batch + (left, 2, right_cols))
    c0 = view[..., 0, :]
    c1 = view[..., 1, :]

    if g_batch:
        g00 = gate[..., 0, 0][:, None, None]
        g01 = gate[..., 0, 1][:, None, None]
        g10 = gate[..., 1, 0][:, None, None]
        g11 = gate[..., 1, 1][:, None, None]
    else:
        g00 = gate[0, 0]
        g01 = gate[0, 1]
        g10 = gate[1, 0]
        g11 = gate[1, 1]

    out = np.empty(out_batch + (left, 2, right_cols), dtype=np.complex128)
    if not g_batch and g01 == 0.0 and g10 == 0.0:
        np.multiply(c0, g00, out=out[..., 0, :])
        np.multiply(c1, g11, out=out[..., 1, :])
    else:
        out[..., 0, :] = g00 * c0 + g01 * c1
        out[..., 1, :] = g10 * c0 + g11 * c1
    return out.reshape(out_batch + (dim_k, dim_k))


def _left_apply_local_2q_adjacent(
    combined: np.ndarray,
    gate: np.ndarray,
    local_wire0: int,
    block_k: int,
) -> np.ndarray:
    """Compute embed(gate, (w, w+1), block_k) @ combined for adjacent local wires."""
    dim_k = 1 << block_k
    left = 1 << local_wire0
    right_cols = (1 << (block_k - 2 - local_wire0)) * dim_k

    c_batch = combined.shape[:-2]
    g_batch = gate.shape[:-2]
    out_batch = g_batch if g_batch else c_batch

    if left == 1:
        view = combined.reshape(c_batch + (4, right_cols))
        out = np.matmul(gate, view)
        return out.reshape(out_batch + (dim_k, dim_k))
    view = combined.reshape(c_batch + (left, 4, right_cols))
    out = np.matmul(gate[..., None, :, :], view)
    return out.reshape(out_batch + (dim_k, dim_k))


def _apply_numpy_batched(
    state: np.ndarray,
    matrix: np.ndarray,
    qubits: tuple[int, ...],
    num_qubits: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a (2**k, 2**k) or (rows, 2**k, 2**k) matrix to (rows, 2**n) state."""
    k = len(qubits)
    if k in (1, 2, 3, 4):
        # Single large BLAS ZGEMM fast path for fixed gates on trailing contiguous wires
        if (
            matrix.ndim == 2
            and state.dtype == matrix.dtype == np.complex128
            and (k == 1 or all(qubits[i] + 1 == qubits[i + 1] for i in range(k - 1)))
            and qubits[-1] == num_qubits - 1
        ):
            dim_k = 1 << k
            rows = state.shape[0]
            left = 1 << qubits[0]
            valid_out = (
                out is not None
                and out.shape == state.shape
                and out.dtype == state.dtype
                and out.flags.c_contiguous
                and out.flags.writeable
                and not np.shares_memory(out, state)
                and not np.shares_memory(out, matrix)
            )
            target = out if valid_out else np.empty_like(state)
            mat_t = np.ascontiguousarray(matrix.T)
            np.matmul(
                state.reshape(rows * left, dim_k),
                mat_t,
                out=target.reshape(rows * left, dim_k),
            )
            return target
    return _apply_numpy(state, matrix, qubits, num_qubits, out=out)


def _apply_diagonal_inplace_numpy(
    state: np.ndarray,
    diag: np.ndarray,
    qubits: tuple[int, ...],
    n: int,
) -> np.ndarray:
    """Multiply (rows, 2**n) state in-place by a local diagonal without materializing
    2**n phases.
    """
    rows = state.shape[0]
    if diag.ndim == 2 and diag.shape[0] == 1 and rows > 1:
        diag = diag[0]
    batched = diag.ndim == 2
    k = len(qubits)

    if k == 1:
        q = qubits[0]
        view = state.reshape(rows, 1 << q, 2, 1 << (n - 1 - q))
        if batched:
            view *= diag[:, None, :, None]
        else:
            view *= diag[None, None, :, None]
        return state

    b_shape = (rows,) if batched else ()
    diag_view = diag.reshape(b_shape + (2,) * k)
    if any(qubits[i] > qubits[i + 1] for i in range(k - 1)):
        order = sorted(range(k), key=qubits.__getitem__)
        sorted_qubits = tuple(qubits[i] for i in order)
        perm = tuple(range(len(b_shape))) + tuple(len(b_shape) + i for i in order)
        diag_view = np.transpose(diag_view, perm)
    else:
        sorted_qubits = qubits

    # Collapse contiguous spectator wires into single axes for minimal-rank strided multiply
    state_dims: list[int] = [rows]
    diag_dims: list[int] = [rows if batched else 1]
    prev = 0
    for q in sorted_qubits:
        if q > prev:
            state_dims.append(1 << (q - prev))
            diag_dims.append(1)
        state_dims.append(2)
        diag_dims.append(2)
        prev = q + 1
    if prev < n:
        state_dims.append(1 << (n - prev))
        diag_dims.append(1)

    state.reshape(state_dims).__imul__(diag_view.reshape(diag_dims))
    return state


def _apply_cz_inplace_numpy(state: np.ndarray, q0: int, q1: int, n: int) -> None:
    """In-place CZ gate on (rows, 2**n) state by negating the |11> strided slice."""
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    rows = state.shape[0]
    view = state.reshape(rows, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (n - 1 - hi))
    np.negative(view[:, :, 1, :, 1, :], out=view[:, :, 1, :, 1, :])


def _apply_rz_inplace_numpy(state: np.ndarray, q: int, angle: float | np.ndarray, n: int) -> None:
    """In-place RZ gate on (rows, 2**n) state without matrix allocation."""
    rows = state.shape[0]
    view = state.reshape(rows, 1 << q, 2, 1 << (n - 1 - q))
    if np.ndim(angle) == 0:
        half = 0.5 * float(angle)
        ep = complex(math.cos(half), math.sin(half))
        view[:, :, 0, :] *= ep.conjugate()
        view[:, :, 1, :] *= ep
    else:
        ang = np.asarray(angle, dtype=np.float64)
        ep = np.exp(0.5j * ang)
        view[:, :, 0, :] *= ep.conj()[:, None, None]
        view[:, :, 1, :] *= ep[:, None, None]


def _apply_rzz_inplace_numpy(
    state: np.ndarray, q0: int, q1: int, angle: float | np.ndarray, n: int
) -> None:
    """In-place RZZ gate on (rows, 2**n) state without matrix allocation."""
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    rows = state.shape[0]
    view = state.reshape(rows, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (n - 1 - hi))
    if np.ndim(angle) == 0:
        half = 0.5 * float(angle)
        ep = complex(math.cos(half), math.sin(half))
        em = ep.conjugate()
        view[:, :, 0, :, 0, :] *= em
        view[:, :, 0, :, 1, :] *= ep
        view[:, :, 1, :, 0, :] *= ep
        view[:, :, 1, :, 1, :] *= em
    else:
        ang = np.asarray(angle, dtype=np.float64)
        ep = np.exp(0.5j * ang)[:, None, None, None]
        em = ep.conj()
        view[:, :, 0, :, 0, :] *= em
        view[:, :, 0, :, 1, :] *= ep
        view[:, :, 1, :, 0, :] *= ep
        view[:, :, 1, :, 1, :] *= em


def _active_col_weights(weights_row: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    cols = np.flatnonzero(weights_row != 0.0)
    if cols.size == 0:
        return None, None
    return cols, np.ascontiguousarray(weights_row[cols], dtype=np.float64)


class HPCBatchSimulator:
    """High-performance batched statevector simulator reusing pre-allocated buffers."""

    def __init__(self, config: HPCBatchConfig | None = None) -> None:
        if config is not None and not isinstance(config, HPCBatchConfig):
            raise ValidationError("config must be an HPCBatchConfig instance.")
        self.config = config or HPCBatchConfig()
        self._ops = _TensorOps()
        self._tls = threading.local()
        self._cache_lock = threading.Lock()
        self._fusion_cache: dict[tuple, tuple[FusedGateBlock, ...]] = {}
        self._fusion_id_cache: dict[tuple, tuple[tuple, tuple[FusedGateBlock, ...]]] = {}
        self._fixed_block_mat_cache: dict[int, tuple[FusedGateBlock, np.ndarray]] = {}
        self._fixed_block_diag_cache: dict[int, tuple[FusedGateBlock, np.ndarray]] = {}
        self._fixed_gate_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._prefix_cache: dict[tuple, tuple[int, np.ndarray]] = {}
        self._prefix_id_cache: dict[tuple, tuple[tuple, int, np.ndarray]] = {}
        self._prefix_cache_bytes: int = 0
        self._obs_plan_cache: dict[tuple, _ObservablePlan] = {}

        use_c = self.config.use_cpu_kernels and _cpu_kernels is not None
        self._use_c = use_c
        self._has_2q = use_c and hasattr(_cpu_kernels, "apply_two_qubit_batch")
        self._has_3q = use_c and hasattr(_cpu_kernels, "apply_three_qubit_batch")
        self._has_4q = use_c and hasattr(_cpu_kernels, "apply_four_qubit_batch")
        self._has_rz = use_c and hasattr(_cpu_kernels, "apply_rz")
        self._has_rzz = use_c and hasattr(_cpu_kernels, "apply_rzz")
        self._has_cz = use_c and hasattr(_cpu_kernels, "apply_cz")
        self._has_diag_phase = use_c and hasattr(_cpu_kernels, "apply_diagonal_phase_batch")
        self._has_z_exp = use_c and hasattr(_cpu_kernels, "expectation_pauli_z_batch")
        self._has_pauli_exp = use_c and hasattr(_cpu_kernels, "pauli_expectation_batch")

    def _get_fused_blocks(
        self, circuit: Circuit, matrix_workspace: int
    ) -> tuple[FusedGateBlock, ...]:
        ops_tuple = circuit.operations
        n = circuit.num_qubits
        width = _fusion_width_for_bytes(self.config.max_fused_qubits, n, matrix_workspace)
        ops_id = (id(ops_tuple), n, width)
        with self._cache_lock:
            id_entry = self._fusion_id_cache.get(ops_id)
        if id_entry is not None and id_entry[0] is ops_tuple:
            return id_entry[1]

        key = (ops_tuple, n, width)
        try:
            with self._cache_lock:
                cached = self._fusion_cache.get(key)
        except TypeError:
            cached = None
            key = None
        if cached is not None:
            with self._cache_lock:
                if len(self._fusion_id_cache) >= _MAX_CACHE_ENTRIES:
                    self._fusion_id_cache.clear()
                self._fusion_id_cache[ops_id] = (ops_tuple, cached)
            return cached

        blocks = fuse_circuit_gates(
            ops_tuple,
            n,
            max_fused_qubits=width,
            # Wide blocks are materialized one at a time, not retained in the plan cache.
            fold_constants=width <= 4,
        )
        with self._cache_lock:
            if key is not None:
                if len(self._fusion_cache) >= _MAX_CACHE_ENTRIES:
                    self._fusion_cache.clear()
                self._fusion_cache[key] = blocks
            if len(self._fusion_id_cache) >= _MAX_CACHE_ENTRIES:
                self._fusion_id_cache.clear()
            self._fusion_id_cache[ops_id] = (ops_tuple, blocks)
        return blocks

    def _state_budget(self, circuit: Circuit) -> int:
        return check_qubit_memory_budget(
            circuit.num_qubits,
            copies=2,
            max_memory_mb=self.config.max_memory_mb,
            max_qubits=self.config.max_qubits,
            label="HPCBatchSimulator statevector",
        )

    def _batch_plan(
        self,
        circuit,
        budget,
        rows,
        output_bytes,
        *,
        reserved_bytes=0,
        state_buffers=5,
        readout_row_bytes=0,
    ):
        """Size a chunk from the actual state, local matrix, and returned-array workspace."""
        available = budget - output_bytes - reserved_bytes
        if available < 0:
            raise ResourceError("HPCBatchSimulator output and inputs exceed the memory budget.")
        if not rows:
            return (), 0
        state_bytes = 16 << circuit.num_qubits
        blocks = self._get_fused_blocks(
            circuit, available - state_buffers * state_bytes - readout_row_bytes
        )
        max_arity = max((len(block.qubits) for block in blocks), default=0)
        matrix_bytes = (48 << (2 * max_arity)) if blocks else 0
        row_bytes = state_buffers * state_bytes + matrix_bytes + readout_row_bytes
        chunk = min(rows, available // row_bytes, self.config.chunk_size or rows)
        if chunk < 1:
            raise ResourceError("HPCBatchSimulator cannot fit one row in the memory budget.")
        return blocks, chunk

    def _get_state_buffers(
        self, rows: int, dim: int, *, init_zero: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.config.reuse_buffers:
            tls = self._tls
            state_buf = getattr(tls, "state_buf", None)
            if state_buf is None or state_buf.shape[0] < rows or state_buf.shape[1] != dim:
                tls.state_buf = np.empty((rows, dim), dtype=np.complex128)
                tls.scratch_buf = np.empty((rows, dim), dtype=np.complex128)
            state = tls.state_buf[:rows, :]
            scratch = tls.scratch_buf[:rows, :]
        else:
            state = np.empty((rows, dim), dtype=np.complex128)
            scratch = np.empty((rows, dim), dtype=np.complex128)
        if init_zero:
            state.fill(0.0)
            state[:, 0] = 1.0
        return state, scratch

    def _get_vjp_buffers(self, rows: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
        if self.config.reuse_buffers:
            tls = self._tls
            vjp_state_buf = getattr(tls, "vjp_state_buf", None)
            if (
                vjp_state_buf is None
                or vjp_state_buf.shape[0] < rows
                or vjp_state_buf.shape[1] != dim
            ):
                tls.vjp_state_buf = np.empty((rows, dim), dtype=np.complex128)
                tls.vjp_scratch_buf = np.empty((rows, dim), dtype=np.complex128)
            return tls.vjp_state_buf[:rows, :], tls.vjp_scratch_buf[:rows, :]
        return (
            np.empty((rows, dim), dtype=np.complex128),
            np.empty((rows, dim), dtype=np.complex128),
        )

    def _get_phase_buffers(
        self, rows: int, dim: int, batched: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        needed = rows * dim if batched else dim
        if self.config.reuse_buffers:
            tls = self._tls
            phase_re_buf = getattr(tls, "phase_re_buf", None)
            if phase_re_buf is None or phase_re_buf.size < needed:
                tls.phase_re_buf = np.empty((needed,), dtype=np.float64)
                tls.phase_im_buf = np.empty((needed,), dtype=np.float64)
            shape = (rows, dim) if batched else (dim,)
            return tls.phase_re_buf[:needed].reshape(shape), tls.phase_im_buf[:needed].reshape(
                shape
            )
        shape = (rows, dim) if batched else (dim,)
        return np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)

    def _get_exp_buffer(self, rows: int, cols: int) -> np.ndarray:
        needed = rows * cols
        if self.config.reuse_buffers:
            tls = self._tls
            exp_buf = getattr(tls, "exp_buf", None)
            if exp_buf is None or exp_buf.size < needed:
                tls.exp_buf = np.empty((needed,), dtype=np.float64)
            return tls.exp_buf[:needed].reshape(rows, cols)
        return np.empty((rows, cols), dtype=np.float64)

    def _block_matrix(
        self,
        block: FusedGateBlock,
        col_dict: dict[str, np.ndarray],
        ops: _TensorOps,
    ) -> np.ndarray:
        if not block.parameters and len(block.qubits) <= 4:
            with self._cache_lock:
                entry = self._fixed_block_mat_cache.get(id(block))
            if entry is not None and entry[0] is block:
                return entry[1]

        k = len(block.qubits)
        pos_map = {q: i for i, q in enumerate(block.qubits)}
        pieces = block.pieces
        num_pieces = len(pieces)
        combined: np.ndarray | None = None
        idx = 0

        while idx < num_pieces:
            piece = pieces[idx]
            if isinstance(piece, FixedMatrix):
                mat = piece.as_numpy()
                if combined is None:
                    combined = mat
                else:
                    combined = (
                        mat @ combined
                        if (combined.ndim == 2 and mat.ndim == 2)
                        else np.matmul(mat, combined)
                    )
                idx += 1
                continue

            pq = piece.qubits
            params = [p.evaluate(col_dict) for p in piece.params]
            mat = _numpy_gate_matrix(piece.name, params, piece.matrix)

            # Fuse consecutive 1-qubit gates acting on the exact same wire at (..., 2, 2) scale
            if len(pq) == 1:
                wire = pq[0]
                next_idx = idx + 1
                while next_idx < num_pieces:
                    nxt = pieces[next_idx]
                    if (
                        isinstance(nxt, FixedMatrix)
                        or len(nxt.qubits) != 1
                        or nxt.qubits[0] != wire
                    ):
                        break
                    nxt_params = [p.evaluate(col_dict) for p in nxt.params]
                    nxt_mat = _numpy_gate_matrix(nxt.name, nxt_params, nxt.matrix)
                    mat = (
                        nxt_mat @ mat
                        if (mat.ndim == 2 and nxt_mat.ndim == 2)
                        else np.matmul(nxt_mat, mat)
                    )
                    next_idx += 1
                idx = next_idx

                if pq == block.qubits:
                    if combined is None:
                        combined = mat
                    else:
                        combined = (
                            mat @ combined
                            if (combined.ndim == 2 and mat.ndim == 2)
                            else np.matmul(mat, combined)
                        )
                elif combined is not None:
                    combined = _left_apply_local_1q(combined, mat, pos_map[wire], k)
                else:
                    combined = embed_numpy_nd(mat, pq, block.qubits)
                continue

            idx += 1
            if pq == block.qubits:
                if combined is None:
                    combined = mat
                else:
                    combined = (
                        mat @ combined
                        if (combined.ndim == 2 and mat.ndim == 2)
                        else np.matmul(mat, combined)
                    )
            elif combined is not None and len(pq) == 2:
                p0 = pos_map[pq[0]]
                p1 = pos_map[pq[1]]
                if p1 == p0 + 1:
                    combined = _left_apply_local_2q_adjacent(combined, mat, p0, k)
                else:
                    emb = embed_numpy_nd(mat, pq, block.qubits)
                    combined = (
                        emb @ combined
                        if (combined.ndim == 2 and emb.ndim == 2)
                        else np.matmul(emb, combined)
                    )
            else:
                emb = embed_numpy_nd(mat, pq, block.qubits)
                if combined is None:
                    combined = emb
                else:
                    combined = (
                        emb @ combined
                        if (combined.ndim == 2 and emb.ndim == 2)
                        else np.matmul(emb, combined)
                    )

        assert combined is not None
        out = _as_c128_contig(combined)
        if not block.parameters and len(block.qubits) <= 4:
            with self._cache_lock:
                if len(self._fixed_block_mat_cache) >= _MAX_CACHE_ENTRIES:
                    self._fixed_block_mat_cache.clear()
                self._fixed_block_mat_cache[id(block)] = (block, out)
        return out

    def _block_diagonal(
        self,
        block: FusedGateBlock,
        col_dict: dict[str, np.ndarray],
        ops: _TensorOps,
    ) -> np.ndarray:
        if not block.parameters and len(block.qubits) <= 4:
            with self._cache_lock:
                entry = self._fixed_block_diag_cache.get(id(block))
            if entry is not None and entry[0] is block:
                return entry[1]

        k = len(block.qubits)
        pos_map = {q: i for i, q in enumerate(block.qubits)}
        diag: np.ndarray | None = None

        for piece in block.pieces:
            if isinstance(piece, FixedMatrix):
                d = np.diag(piece.as_numpy())
                piece_qubits = block.qubits
            else:
                params = [p.evaluate(col_dict) for p in piece.params]
                mat = _numpy_gate_matrix(piece.name, params, piece.matrix)
                d = np.diagonal(mat, axis1=-2, axis2=-1)
                piece_qubits = piece.qubits

            b_shape = d.shape[:-1]
            if piece_qubits == block.qubits:
                d_bcast = d
            else:
                d_view = d.reshape(b_shape + (2,) * len(piece_qubits))
                if tuple(piece_qubits) != tuple(q for q in block.qubits if q in piece_qubits):
                    order_in_block = [i for i, q in enumerate(block.qubits) if q in piece_qubits]
                    src_pos = {q: i for i, q in enumerate(piece_qubits)}
                    perm = tuple(range(len(b_shape))) + tuple(
                        len(b_shape) + src_pos[block.qubits[i]] for i in order_in_block
                    )
                    d_view = np.transpose(d_view, perm)
                target_shape = list(b_shape) + [1] * k
                for q in piece_qubits:
                    target_shape[len(b_shape) + pos_map[q]] = 2
                d_aligned = d_view.reshape(target_shape)
                d_bcast = np.broadcast_to(d_aligned, b_shape + (2,) * k).reshape(
                    b_shape + (1 << k,)
                )
            diag = d_bcast if diag is None else (diag * d_bcast)

        assert diag is not None
        if not block.parameters and len(block.qubits) <= 4:
            diag = _as_c128_contig(diag)
            with self._cache_lock:
                if len(self._fixed_block_diag_cache) >= _MAX_CACHE_ENTRIES:
                    self._fixed_block_diag_cache.clear()
                self._fixed_block_diag_cache[id(block)] = (block, diag)
        return diag

    def _apply_diagonal_block_fast(
        self,
        state: np.ndarray,
        block: FusedGateBlock,
        col_dict: dict[str, np.ndarray],
        n: int,
        ops: _TensorOps,
    ) -> np.ndarray:
        if self._use_c and len(block.pieces) == 1:
            piece = block.pieces[0]
            if not isinstance(piece, FixedMatrix):
                pname = piece.name
                if pname == "rz" and self._has_rz:
                    angle = piece.params[0].evaluate(col_dict)
                    ang_arg = (
                        float(angle)
                        if np.ndim(angle) == 0
                        else _as_f64_contig(np.asarray(angle, dtype=np.float64))
                    )
                    _cpu_kernels.apply_rz(state, 1 << (n - 1 - piece.qubits[0]), ang_arg, True)
                    return state
                if pname == "rzz" and self._has_rzz:
                    angle = piece.params[0].evaluate(col_dict)
                    ang_arg = (
                        float(angle)
                        if np.ndim(angle) == 0
                        else _as_f64_contig(np.asarray(angle, dtype=np.float64))
                    )
                    _cpu_kernels.apply_rzz(
                        state,
                        1 << (n - 1 - piece.qubits[0]),
                        1 << (n - 1 - piece.qubits[1]),
                        ang_arg,
                        True,
                    )
                    return state
                if pname == "cz" and self._has_cz:
                    _cpu_kernels.apply_cz(
                        state,
                        1 << (n - 1 - piece.qubits[0]),
                        1 << (n - 1 - piece.qubits[1]),
                        True,
                    )
                    return state

        diag = self._block_diagonal(block, col_dict, ops)
        if not self._has_diag_phase:
            return _apply_diagonal_inplace_numpy(state, diag, block.qubits, n)

        rows, dim = state.shape
        if diag.ndim == 2 and diag.shape[0] == 1 and rows > 1:
            diag = diag[0]
        batched = diag.ndim == 2
        k = len(block.qubits)
        b_shape = (rows,) if batched else ()
        target_shape = list(b_shape) + [1] * n
        for q in block.qubits:
            target_shape[len(b_shape) + q] = 2
        diag_view = diag.reshape(b_shape + (2,) * k)
        if k > 1 and any(block.qubits[i] > block.qubits[i + 1] for i in range(k - 1)):
            order = sorted(range(k), key=block.qubits.__getitem__)
            perm = tuple(range(len(b_shape))) + tuple(len(b_shape) + i for i in order)
            diag_view = np.transpose(diag_view, perm)
        diag_view = diag_view.reshape(target_shape)
        full_diag = np.broadcast_to(diag_view, b_shape + (2,) * n).reshape(b_shape + (dim,))

        phases_re, phases_im = self._get_phase_buffers(rows, dim, batched)
        np.copyto(phases_re, full_diag.real)
        np.copyto(phases_im, full_diag.imag)
        _cpu_kernels.apply_diagonal_phase_batch(state, phases_re, phases_im, True)
        return state

    def _evolve_blocks(
        self,
        state: np.ndarray,
        scratch: np.ndarray,
        blocks: Sequence[FusedGateBlock],
        col_dict: dict[str, np.ndarray],
        n: int,
    ) -> np.ndarray:
        dim = 1 << n
        ops = self._ops
        use_c = self._use_c
        has_2q = self._has_2q
        has_3q = self._has_3q
        has_4q = self._has_4q
        diag_fusion = self.config.enable_diagonal_fusion

        for block in blocks:
            k = len(block.qubits)
            if k == 0:
                continue
            if diag_fusion and block.is_diagonal:
                state = self._apply_diagonal_block_fast(state, block, col_dict, n, ops)
                continue

            mat = self._block_matrix(block, col_dict, ops)
            if mat.ndim == 3 and mat.shape[0] == 1:
                mat = _as_c128_contig(mat[0])

            if has_2q and k == 2 and dim >= 4:
                _cpu_kernels.apply_two_qubit_batch(
                    state, mat, block.qubits[0], block.qubits[1], True
                )
            elif use_c and k in (1, 2) and dim >= (1 << k):
                q0 = block.qubits[0]
                m0 = 1 << (n - 1 - q0)
                m1 = (1 << (n - 1 - block.qubits[1])) if k == 2 else 0
                _cpu_kernels.apply(state, mat, scratch, m0, m1, True)
                state, scratch = scratch, state
            elif has_3q and k == 3 and dim >= 8:
                _cpu_kernels.apply_three_qubit_batch(
                    state,
                    mat,
                    scratch,
                    1 << (n - 1 - block.qubits[0]),
                    1 << (n - 1 - block.qubits[1]),
                    1 << (n - 1 - block.qubits[2]),
                    True,
                )
                state, scratch = scratch, state
            elif has_4q and k == 4 and dim >= 16:
                _cpu_kernels.apply_four_qubit_batch(state, mat, *block.qubits, True)
            else:
                out = _apply_numpy_batched(state, mat, block.qubits, n, out=scratch)
                if out is scratch:
                    state, scratch = scratch, state
                elif self.config.reuse_buffers:
                    np.copyto(scratch, out)
                    state, scratch = scratch, state
                else:
                    state = out
        return state

    def _get_prefix_state(
        self,
        circuit: Circuit,
        blocks: tuple[FusedGateBlock, ...],
    ) -> tuple[int, np.ndarray | None]:
        """Compute and cache the shared statevector of leading non-parameterized blocks."""
        n = circuit.num_qubits
        ops_id = (id(blocks), n)
        with self._cache_lock:
            id_entry = self._prefix_id_cache.get(ops_id)
        if id_entry is not None and id_entry[0] is blocks:
            return id_entry[1], id_entry[2]

        prefix_len = 0
        for b in blocks:
            if b.parameters:
                break
            prefix_len += 1
        if prefix_len == 0:
            return 0, None

        dim = 1 << n
        entry_bytes = dim * 16
        if entry_bytes > _MAX_PREFIX_ENTRY_BYTES:
            return 0, None

        key: tuple | None = (
            blocks,
            n,
            self.config.enable_diagonal_fusion,
        )
        try:
            with self._cache_lock:
                cached = self._prefix_cache.get(key)
        except TypeError:
            cached = None
            key = None
        if cached is not None:
            with self._cache_lock:
                if len(self._prefix_id_cache) >= _MAX_CACHE_ENTRIES:
                    self._prefix_id_cache.clear()
                self._prefix_id_cache[ops_id] = (blocks, cached[0], cached[1])
            return cached

        p_state = np.zeros((1, dim), dtype=np.complex128)
        p_state[0, 0] = 1.0
        p_scratch = np.empty((1, dim), dtype=np.complex128)
        evolved = self._evolve_blocks(p_state, p_scratch, blocks[:prefix_len], {}, n)
        prefix_vec = _as_c128_contig(evolved).copy()
        prefix_vec.flags.writeable = False

        with self._cache_lock:
            if key is not None:
                if (
                    len(self._prefix_cache) >= _MAX_CACHE_ENTRIES
                    or self._prefix_cache_bytes + entry_bytes > _MAX_PREFIX_CACHE_BYTES
                ):
                    self._prefix_cache.clear()
                    self._prefix_id_cache.clear()
                    self._prefix_cache_bytes = 0
                self._prefix_cache[key] = (prefix_len, prefix_vec)
                self._prefix_cache_bytes += entry_bytes
            if len(self._prefix_id_cache) >= _MAX_CACHE_ENTRIES:
                self._prefix_id_cache.clear()
            self._prefix_id_cache[ops_id] = (blocks, prefix_len, prefix_vec)
        return prefix_len, prefix_vec

    def _run_chunk(
        self,
        circuit: Circuit,
        blocks: tuple[FusedGateBlock, ...],
        col_dict: dict[str, np.ndarray],
        rows: int,
    ) -> np.ndarray:
        n = circuit.num_qubits
        dim = 1 << n
        if rows == 0:
            state, _ = self._get_state_buffers(0, dim, init_zero=False)
            return state

        prefix_len, prefix_vec = self._get_prefix_state(circuit, blocks)
        if prefix_vec is not None:
            state, scratch = self._get_state_buffers(rows, dim, init_zero=False)
            state[:] = prefix_vec
            active_blocks = blocks[prefix_len:]
        else:
            state, scratch = self._get_state_buffers(rows, dim, init_zero=True)
            active_blocks = blocks

        if active_blocks:
            state = self._evolve_blocks(state, scratch, active_blocks, col_dict, n)

        gp = circuit.global_phase.evaluate(col_dict)
        if np.ndim(gp) == 0:
            gpf = float(gp)
            if gpf != 0.0:
                state *= np.exp(1j * gpf)
        else:
            state *= np.exp(1j * np.asarray(gp, dtype=np.float64))[:, None]

        return state

    def _compile_observable_plan(
        self,
        obs_norm: tuple,
        single: bool,
        n: int,
    ) -> _ObservablePlan:
        num_obs = len(obs_norm)
        z_index: dict[str, int] = {}
        xyz_index: dict[str, int] = {}
        z_words: list[str] = []
        xyz_words: list[str] = []
        z_entries: list[tuple[int, int, float]] = []
        xyz_entries: list[tuple[int, int, float]] = []

        for j, ob in enumerate(obs_norm):
            if not isinstance(ob, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)):
                raise ValidationError(
                    "observables must contain PauliString, SparsePauliString, "
                    "Hamiltonian, or SparseHamiltonian."
                )
            for term in _pauli_terms(ob):
                word = _dense_word(term)
                if len(word) != n:
                    raise ValidationError(
                        f"Observable width {len(word)} differs from circuit width {n}."
                    )
                coeff = float(term.coefficient)
                if "X" not in word and "Y" not in word:
                    idx = z_index.get(word)
                    if idx is None:
                        idx = len(z_words)
                        z_index[word] = idx
                        z_words.append(word)
                    z_entries.append((idx, j, coeff))
                else:
                    idx = xyz_index.get(word)
                    if idx is None:
                        idx = len(xyz_words)
                        xyz_index[word] = idx
                        xyz_words.append(word)
                    xyz_entries.append((idx, j, coeff))

        dim = 1 << n
        budget = resolve_memory_budget_bytes(self.config.max_memory_mb)
        weight_bytes = 8 * num_obs * (len(z_words) + len(xyz_words))
        if weight_bytes > budget:
            raise ResourceError("HPCBatchSimulator observable weights exceed the memory budget.")
        table_budget = min(_MAX_OBS_PLAN_TABLE_BYTES, (budget - weight_bytes) // 4)

        z_masks: np.ndarray | None = None
        z_weights: np.ndarray | None = None
        z_diag_matrix: np.ndarray | None = None
        z_diag_cols: np.ndarray | None = None
        if z_words:
            num_z = len(z_words)
            if n <= 63:
                z_masks = np.empty((num_z,), dtype=np.uint64)
                for idx, w in enumerate(z_words):
                    m = 0
                    for q, p in enumerate(w):
                        if p == "Z":
                            m |= 1 << (n - 1 - q)
                    z_masks[idx] = m
            z_weights = np.zeros((num_z, num_obs), dtype=np.float64)
            for idx, j, coeff in z_entries:
                z_weights[idx, j] += coeff

            active_z_cols = np.flatnonzero(np.any(z_weights != 0.0, axis=0))
            if (
                active_z_cols.size > 0
                and n <= 63
                and z_masks is not None
                and dim * active_z_cols.size * 8 <= table_budget
            ):
                basis = np.arange(dim, dtype=np.int64)
                diag_mat = np.zeros((dim, active_z_cols.size), dtype=np.float64)
                sub_w = z_weights[:, active_z_cols]
                for idx in range(num_z):
                    mask = int(z_masks[idx])
                    if mask == 0:
                        eigs = np.ones((dim,), dtype=np.float64)
                    else:
                        eigs = np.where(_numpy_parity(basis, mask), -1.0, 1.0)
                    row_w = sub_w[idx]
                    for col_i in range(active_z_cols.size):
                        c = row_w[col_i]
                        if c != 0.0:
                            diag_mat[:, col_i] += c * eigs
                z_diag_matrix = np.ascontiguousarray(diag_mat)
                z_diag_cols = active_z_cols
                table_budget -= z_diag_matrix.nbytes

        xyz_flips: np.ndarray | None = None
        xyz_signs: np.ndarray | None = None
        xyz_y_cnts: np.ndarray | None = None
        xyz_weights: np.ndarray | None = None
        strided_1q_list: list[_Strided1QSpec] = []
        strided_2q_list: list[_Strided2QSpec] = []
        xyz_flip_groups: tuple[_FlipGroup, ...] | None = None
        fallback_indices: list[int] = []

        if xyz_words:
            num_xyz = len(xyz_words)
            if n <= 63:
                xyz_flips = np.empty((num_xyz,), dtype=np.uint64)
                xyz_signs = np.empty((num_xyz,), dtype=np.uint64)
                xyz_y_cnts = np.empty((num_xyz,), dtype=np.uint32)
                for idx, w in enumerate(xyz_words):
                    f, s = _masks(w[::-1])
                    xyz_flips[idx] = f
                    xyz_signs[idx] = s
                    xyz_y_cnts[idx] = w.count("Y")
            xyz_weights = np.zeros((num_xyz, num_obs), dtype=np.float64)
            for idx, j, coeff in xyz_entries:
                xyz_weights[idx, j] += coeff

            # Partition XYZ words into zero-copy strided 1q/2q fast paths vs general flip groups
            s1_map: dict[int, dict[str, int]] = {}
            s2_map: dict[tuple[int, int], dict[str, int]] = {}
            general_indices: list[int] = []

            for idx, w in enumerate(xyz_words):
                non_id = [(q, ch) for q, ch in enumerate(w) if ch != "I"]
                if len(non_id) == 1 and non_id[0][1] in ("X", "Y"):
                    q0, p0 = non_id[0]
                    s1_map.setdefault(q0, {})[p0] = idx
                elif len(non_id) == 2 and non_id[0][1] in ("X", "Y") and non_id[1][1] in ("X", "Y"):
                    pair = (non_id[0][0], non_id[1][0])
                    s2_map.setdefault(pair, {})[non_id[0][1] + non_id[1][1]] = idx
                else:
                    general_indices.append(idx)

            for wire, pmap in s1_map.items():
                xc, xw = (
                    _active_col_weights(xyz_weights[pmap["X"]]) if "X" in pmap else (None, None)
                )
                yc, yw = (
                    _active_col_weights(xyz_weights[pmap["Y"]]) if "Y" in pmap else (None, None)
                )
                if xc is not None or yc is not None:
                    strided_1q_list.append(_Strided1QSpec(wire, xc, xw, yc, yw))

            for (q0, q1), pmap in s2_map.items():
                xxc, xxw = (
                    _active_col_weights(xyz_weights[pmap["XX"]]) if "XX" in pmap else (None, None)
                )
                yyc, yyw = (
                    _active_col_weights(xyz_weights[pmap["YY"]]) if "YY" in pmap else (None, None)
                )
                xyc, xyw = (
                    _active_col_weights(xyz_weights[pmap["XY"]]) if "XY" in pmap else (None, None)
                )
                yxc, yxw = (
                    _active_col_weights(xyz_weights[pmap["YX"]]) if "YX" in pmap else (None, None)
                )
                if any(c is not None for c in (xxc, yyc, xyc, yxc)):
                    strided_2q_list.append(
                        _Strided2QSpec(q0, q1, xxc, xxw, yyc, yyw, xyc, xyw, yxc, yxw)
                    )

            half_dim = dim >> 1
            if general_indices:
                if (
                    n <= 63
                    and xyz_flips is not None
                    and xyz_signs is not None
                    and xyz_y_cnts is not None
                    and half_dim > 0
                    and half_dim * 16 <= table_budget
                ):
                    groups_by_flip: dict[int, list[int]] = {}
                    for idx in general_indices:
                        f_int = int(xyz_flips[idx])
                        groups_by_flip.setdefault(f_int, []).append(idx)

                    total_table_bytes = 0
                    compiled_groups: list[_FlipGroup] = []
                    base_range = np.arange(half_dim, dtype=np.int64)
                    budget_ok = True

                    for f_int, word_indices in groups_by_flip.items():
                        if total_table_bytes + half_dim * 16 > table_budget:
                            budget_ok = False
                            break
                        pivot = 1 << (f_int.bit_length() - 1)
                        idx_a = ((base_range & -pivot) << 1) | (base_range & (pivot - 1))
                        idx_b = idx_a ^ f_int

                        re_words = [i for i in word_indices if (int(xyz_y_cnts[i]) & 1) == 0]
                        im_words = [i for i in word_indices if (int(xyz_y_cnts[i]) & 1) == 1]

                        cols_re: np.ndarray | None = None
                        w_re: np.ndarray | None = None
                        if re_words:
                            sub_w = xyz_weights[re_words]
                            active_re = np.flatnonzero(np.any(sub_w != 0.0, axis=0))
                            if active_re.size > 0:
                                need = half_dim * (2 * 8 + active_re.size * 8)
                                if total_table_bytes + need > table_budget:
                                    budget_ok = False
                                    break
                                mat_re = np.zeros((half_dim, active_re.size), dtype=np.float64)
                                for wi in re_words:
                                    s_int = int(xyz_signs[wi])
                                    y_c = int(xyz_y_cnts[wi])
                                    scale = 2.0 * (-1.0 if (y_c & 2) else 1.0)
                                    eigs = (
                                        np.full((half_dim,), scale, dtype=np.float64)
                                        if s_int == 0
                                        else np.where(_numpy_parity(idx_a, s_int), -scale, scale)
                                    )
                                    row_w = xyz_weights[wi, active_re]
                                    for col_i in range(active_re.size):
                                        c = row_w[col_i]
                                        if c != 0.0:
                                            mat_re[:, col_i] += c * eigs
                                cols_re = active_re
                                w_re = np.ascontiguousarray(mat_re)
                                total_table_bytes += mat_re.nbytes

                        cols_im: np.ndarray | None = None
                        w_im: np.ndarray | None = None
                        if im_words:
                            sub_w = xyz_weights[im_words]
                            active_im = np.flatnonzero(np.any(sub_w != 0.0, axis=0))
                            if active_im.size > 0:
                                need = half_dim * (2 * 8 + active_im.size * 8)
                                if total_table_bytes + need > table_budget:
                                    budget_ok = False
                                    break
                                mat_im = np.zeros((half_dim, active_im.size), dtype=np.float64)
                                for wi in im_words:
                                    s_int = int(xyz_signs[wi])
                                    y_c = int(xyz_y_cnts[wi])
                                    scale = -2.0 * (-1.0 if (y_c & 2) else 1.0)
                                    eigs = (
                                        np.full((half_dim,), scale, dtype=np.float64)
                                        if s_int == 0
                                        else np.where(_numpy_parity(idx_a, s_int), -scale, scale)
                                    )
                                    row_w = xyz_weights[wi, active_im]
                                    for col_i in range(active_im.size):
                                        c = row_w[col_i]
                                        if c != 0.0:
                                            mat_im[:, col_i] += c * eigs
                                cols_im = active_im
                                w_im = np.ascontiguousarray(mat_im)
                                total_table_bytes += mat_im.nbytes

                        if cols_re is not None or cols_im is not None:
                            total_table_bytes += idx_a.nbytes + idx_b.nbytes
                            compiled_groups.append(
                                _FlipGroup(
                                    idx_a=np.ascontiguousarray(idx_a, dtype=np.intp),
                                    idx_b=np.ascontiguousarray(idx_b, dtype=np.intp),
                                    cols_re=cols_re,
                                    weights_re=w_re,
                                    cols_im=cols_im,
                                    weights_im=w_im,
                                )
                            )

                    if budget_ok:
                        xyz_flip_groups = tuple(compiled_groups)
                    else:
                        fallback_indices = general_indices
                else:
                    fallback_indices = general_indices

        return _ObservablePlan(
            single=single,
            num_obs=num_obs,
            z_words=tuple(z_words),
            z_entries=tuple(z_entries),
            z_masks=z_masks,
            z_weights=z_weights,
            z_diag_matrix=z_diag_matrix,
            z_diag_cols=z_diag_cols,
            xyz_words=tuple(xyz_words),
            xyz_entries=tuple(xyz_entries),
            xyz_flips=xyz_flips,
            xyz_signs=xyz_signs,
            xyz_y_cnts=xyz_y_cnts,
            xyz_weights=xyz_weights,
            xyz_strided_1q=tuple(strided_1q_list),
            xyz_strided_2q=tuple(strided_2q_list),
            xyz_flip_groups=xyz_flip_groups,
            xyz_fallback_indices=tuple(fallback_indices),
        )

    @staticmethod
    def _observable_plan_bytes(plan: _ObservablePlan) -> int:
        groups = (
            *plan.xyz_strided_1q,
            *plan.xyz_strided_2q,
            *(plan.xyz_flip_groups or ()),
        )
        return sum(
            value.nbytes
            for item in (plan, *groups)
            for value in vars(item).values()
            if isinstance(value, np.ndarray)
        )

    def _get_observable_plan(self, observables, n: int) -> _ObservablePlan:
        single = isinstance(
            observables, (str, PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        )
        obs_list = (observables,) if single else tuple(observables)
        if not obs_list:
            raise ValidationError("At least one observable is required.")
        obs_norm = tuple(PauliString(o) if isinstance(o, str) else o for o in obs_list)

        key_parts = []
        cacheable = True
        for ob in obs_norm:
            k = _obs_cache_key(ob)
            if k is None:
                cacheable = False
                break
            key_parts.append(k)

        cache_key = (single, n, tuple(key_parts)) if cacheable else None
        if cache_key is not None:
            with self._cache_lock:
                cached = self._obs_plan_cache.get(cache_key)
            if cached is not None:
                return cached

        plan = self._compile_observable_plan(obs_norm, single, n)
        if cache_key is not None:
            with self._cache_lock:
                if len(self._obs_plan_cache) >= _MAX_CACHE_ENTRIES:
                    self._obs_plan_cache.clear()
                self._obs_plan_cache[cache_key] = plan
        return plan

    def _compute_expectations(
        self,
        state: np.ndarray,
        observables,
        n: int,
        *,
        plan: _ObservablePlan | None = None,
    ) -> np.ndarray:
        if plan is None:
            plan = self._get_observable_plan(observables, n)

        rows = state.shape[0]
        num_obs = plan.num_obs
        if rows == 0:
            return (
                np.empty((0,), dtype=np.float64)
                if plan.single
                else np.empty((0, num_obs), dtype=np.float64)
            )

        result = np.zeros((rows, num_obs), dtype=np.float64)

        if plan.z_words:
            num_z = len(plan.z_words)
            if self._has_z_exp and n <= 63 and plan.z_masks is not None:
                z_out = self._get_exp_buffer(rows, num_z)
                _cpu_kernels.expectation_pauli_z_batch(state, plan.z_masks, z_out, True)
                if num_z == 1 and len(plan.z_entries) == 1:
                    _, j, coeff = plan.z_entries[0]
                    result[:, j] += coeff * z_out[:, 0]
                else:
                    assert plan.z_weights is not None
                    result += z_out @ plan.z_weights
            elif plan.z_diag_matrix is not None and plan.z_diag_cols is not None:
                probs = state.real * state.real + state.imag * state.imag
                if plan.z_diag_cols.size == num_obs:
                    np.matmul(probs, plan.z_diag_matrix, out=result)
                else:
                    result[:, plan.z_diag_cols] += probs @ plan.z_diag_matrix
            else:
                z_out = self._get_exp_buffer(rows, num_z)
                for idx, w in enumerate(plan.z_words):
                    z_out[:, idx] = np.asarray(_numpy_pauli_expectation(state, w), dtype=np.float64)
                if num_z == 1 and len(plan.z_entries) == 1:
                    _, j, coeff = plan.z_entries[0]
                    result[:, j] += coeff * z_out[:, 0]
                else:
                    assert plan.z_weights is not None
                    result += z_out @ plan.z_weights

        if plan.xyz_words:
            num_xyz = len(plan.xyz_words)
            if (
                self._has_pauli_exp
                and n <= 63
                and plan.xyz_flips is not None
                and plan.xyz_signs is not None
                and plan.xyz_y_cnts is not None
            ):
                xyz_out = self._get_exp_buffer(rows, num_xyz)
                _cpu_kernels.pauli_expectation_batch(
                    state, plan.xyz_flips, plan.xyz_signs, plan.xyz_y_cnts, xyz_out, True
                )
                if num_xyz == 1 and len(plan.xyz_entries) == 1:
                    _, j, coeff = plan.xyz_entries[0]
                    result[:, j] += coeff * xyz_out[:, 0]
                else:
                    assert plan.xyz_weights is not None
                    result += xyz_out @ plan.xyz_weights
            else:
                # 1. Zero-copy strided 1-qubit X/Y expectations
                for spec in plan.xyz_strided_1q:
                    w = spec.wire
                    v = state.reshape(rows, 1 << w, 2, 1 << (n - 1 - w))
                    s0 = v[:, :, 0, :]
                    s1 = v[:, :, 1, :]
                    if spec.x_cols is not None and spec.x_weights is not None:
                        val_x = 2.0 * (
                            np.einsum("bij,bij->b", s0.real, s1.real)
                            + np.einsum("bij,bij->b", s0.imag, s1.imag)
                        )
                        result[:, spec.x_cols] += val_x[:, None] * spec.x_weights[None, :]
                    if spec.y_cols is not None and spec.y_weights is not None:
                        val_y = 2.0 * (
                            np.einsum("bij,bij->b", s0.real, s1.imag)
                            - np.einsum("bij,bij->b", s0.imag, s1.real)
                        )
                        result[:, spec.y_cols] += val_y[:, None] * spec.y_weights[None, :]

                # 2. Zero-copy strided 2-qubit XX/YY/XY/YX expectations
                for spec2 in plan.xyz_strided_2q:
                    q0, q1 = spec2.q0, spec2.q1
                    if q1 == q0 + 1:
                        v2 = state.reshape(rows, 1 << q0, 4, 1 << (n - 2 - q0))
                        s00, s01, s10, s11 = (
                            v2[:, :, 0, :],
                            v2[:, :, 1, :],
                            v2[:, :, 2, :],
                            v2[:, :, 3, :],
                        )
                        sub = "bij,bij->b"
                    else:
                        v2 = state.reshape(
                            rows, 1 << q0, 2, 1 << (q1 - q0 - 1), 2, 1 << (n - 1 - q1)
                        )
                        s00 = v2[:, :, 0, :, 0, :]
                        s01 = v2[:, :, 0, :, 1, :]
                        s10 = v2[:, :, 1, :, 0, :]
                        s11 = v2[:, :, 1, :, 1, :]
                        sub = "bijk,bijk->b"

                    if spec2.xx_cols is not None or spec2.yy_cols is not None:
                        r03 = np.einsum(sub, s00.real, s11.real) + np.einsum(
                            sub, s00.imag, s11.imag
                        )
                        r12 = np.einsum(sub, s01.real, s10.real) + np.einsum(
                            sub, s01.imag, s10.imag
                        )
                        if spec2.xx_cols is not None and spec2.xx_weights is not None:
                            val_xx = 2.0 * (r03 + r12)
                            result[:, spec2.xx_cols] += val_xx[:, None] * spec2.xx_weights[None, :]
                        if spec2.yy_cols is not None and spec2.yy_weights is not None:
                            val_yy = 2.0 * (r12 - r03)
                            result[:, spec2.yy_cols] += val_yy[:, None] * spec2.yy_weights[None, :]

                    if spec2.xy_cols is not None or spec2.yx_cols is not None:
                        i03 = np.einsum(sub, s00.real, s11.imag) - np.einsum(
                            sub, s00.imag, s11.real
                        )
                        i12 = np.einsum(sub, s01.real, s10.imag) - np.einsum(
                            sub, s01.imag, s10.real
                        )
                        if spec2.xy_cols is not None and spec2.xy_weights is not None:
                            val_xy = 2.0 * (i03 - i12)
                            result[:, spec2.xy_cols] += val_xy[:, None] * spec2.xy_weights[None, :]
                        if spec2.yx_cols is not None and spec2.yx_weights is not None:
                            val_yx = 2.0 * (i03 + i12)
                            result[:, spec2.yx_cols] += val_yx[:, None] * spec2.yx_weights[None, :]

                # 3. General flip-grouped multi-qubit XYZ expectations
                if plan.xyz_flip_groups is not None:
                    for grp in plan.xyz_flip_groups:
                        sa = state[:, grp.idx_a]
                        sb = state[:, grp.idx_b]
                        if grp.weights_re is not None and grp.weights_im is not None:
                            prod = np.conj(sb) * sa
                            assert grp.cols_re is not None and grp.cols_im is not None
                            result[:, grp.cols_re] += prod.real @ grp.weights_re
                            result[:, grp.cols_im] += prod.imag @ grp.weights_im
                        elif grp.weights_re is not None:
                            assert grp.cols_re is not None
                            prod_re = sa.real * sb.real + sa.imag * sb.imag
                            result[:, grp.cols_re] += prod_re @ grp.weights_re
                        elif grp.weights_im is not None:
                            assert grp.cols_im is not None
                            prod_im = sa.imag * sb.real - sa.real * sb.imag
                            result[:, grp.cols_im] += prod_im @ grp.weights_im

                # 4. Large-qubit tiled fallback if plan table budget was exceeded
                if plan.xyz_fallback_indices:
                    assert plan.xyz_weights is not None
                    for idx in plan.xyz_fallback_indices:
                        val = np.asarray(
                            _numpy_pauli_expectation(state, plan.xyz_words[idx]), dtype=np.float64
                        )
                        cols, wts = _active_col_weights(plan.xyz_weights[idx])
                        if cols is not None and wts is not None:
                            result[:, cols] += val[:, None] * wts[None, :]

        return result[:, 0] if plan.single else result

    def run_batch(
        self,
        circuit: Circuit,
        bindings_list: Sequence[Mapping[str, object]] | Mapping[str, object] | None,
        *,
        observables=None,
    ) -> np.ndarray:
        """Execute a circuit across a batch of parameter bindings.

        Returns statevectors of shape (batch_size, 2**n) if observables is None,
        or expectation values of shape (batch_size,) / (batch_size, M) otherwise.
        """
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        budget = self._state_budget(circuit)
        batch_size, col_dict = _normalize_bindings_batch(circuit, bindings_list)
        obs_plan = self._get_observable_plan(observables, n) if observables is not None else None
        if obs_plan is None:
            shape, dtype = (batch_size, 1 << n), np.dtype(np.complex128)
            readout_bytes = plan_bytes = 0
        else:
            shape = (batch_size,) if obs_plan.single else (batch_size, obs_plan.num_obs)
            dtype = np.dtype(np.float64)
            readout_bytes = 8 * (
                len(obs_plan.z_words) + len(obs_plan.xyz_words) + 2 * obs_plan.num_obs
            )
            plan_bytes = self._observable_plan_bytes(obs_plan)
        blocks, chunk = self._batch_plan(
            circuit,
            budget,
            batch_size,
            math.prod(shape) * dtype.itemsize,
            reserved_bytes=plan_bytes + sum(v.nbytes for v in col_dict.values()),
            readout_row_bytes=readout_bytes,
        )
        if not batch_size:
            return np.empty(shape, dtype=dtype)
        if chunk == batch_size:
            state = self._run_chunk(circuit, blocks, col_dict, batch_size)
            if obs_plan is None:
                return state.copy() if self.config.reuse_buffers else state
            return self._compute_expectations(state, observables, n, plan=obs_plan)

        output = np.empty(shape, dtype=dtype)
        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            sub_cols = {k: v[start:end] for k, v in col_dict.items()}
            state = self._run_chunk(circuit, blocks, sub_cols, end - start)
            if obs_plan is None:
                output[start:end] = state
            else:
                output[start:end] = self._compute_expectations(state, observables, n, plan=obs_plan)
        return output

    def probabilities_batch(
        self,
        circuit: Circuit,
        bindings_list: Sequence[Mapping[str, object]] | Mapping[str, object] | None,
    ) -> np.ndarray:
        """Compute computational-basis probabilities of shape (batch_size, 2**n)."""
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        budget = self._state_budget(circuit)

        batch_size, col_dict = _normalize_bindings_batch(circuit, bindings_list)
        dim = 1 << n
        if batch_size == 0:
            return np.empty((0, dim), dtype=np.float64)

        blocks, chunk = self._batch_plan(
            circuit,
            budget,
            batch_size,
            8 * batch_size * dim,
            reserved_bytes=sum(v.nbytes for v in col_dict.values()),
        )
        if chunk == batch_size:
            state = self._run_chunk(circuit, blocks, col_dict, batch_size)
            return state.real * state.real + state.imag * state.imag

        out = np.empty((batch_size, dim), dtype=np.float64)
        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            sub_cols = {k: v[start:end] for k, v in col_dict.items()}
            state = self._run_chunk(circuit, blocks, sub_cols, end - start)
            np.multiply(state.real, state.real, out=out[start:end])
            out[start:end] += state.imag * state.imag
        return out

    def sample_batch(
        self,
        circuit: Circuit,
        bindings_list: Sequence[Mapping[str, object]] | Mapping[str, object] | None,
        *,
        shots: int = 1024,
        seed: int | np.random.Generator | None = None,
        return_counts: bool = False,
    ) -> np.ndarray | list[dict[str, int]]:
        """Draw batched measurement shots via vectorized inverse-CDF sampling.

        Returns an int64 array of shape (batch_size, shots) with outcome indices in
        [0, 2**n - 1], or a list of bitstring count dicts when return_counts=True.
        """
        if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
            raise ValidationError("shots must be a positive integer.")

        probs = self.probabilities_batch(circuit, bindings_list)
        batch_size, dim = probs.shape
        if batch_size == 0:
            return [] if return_counts else np.empty((0, shots), dtype=np.int64)

        budget = resolve_memory_budget_bytes(self.config.max_memory_mb)
        if probs.nbytes + (batch_size + 2) * shots * 8 > budget:
            raise ResourceError("HPCBatchSimulator samples exceed the memory budget.")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        cdf = np.cumsum(probs, axis=-1, out=probs)
        row_totals = cdf[:, -1:]
        safe_totals = np.where(row_totals > 0.0, row_totals, 1.0)
        cdf /= safe_totals
        cdf[:, -1] = 1.0

        samples = np.empty((batch_size, shots), dtype=np.int64)
        max_idx = dim - 1
        for b in range(batch_size):
            idx = np.searchsorted(cdf[b], rng.random(shots), side="right")
            np.minimum(idx, max_idx, out=samples[b])

        if not return_counts:
            return samples

        n = circuit.num_qubits
        counts_list: list[dict[str, int]] = []
        for b in range(batch_size):
            uniq, cnts = np.unique(samples[b], return_counts=True)
            counts_list.append(
                {format(int(k), f"0{n}b"): int(v) for k, v in zip(uniq, cnts, strict=False)}
            )
        return counts_list

    def benchmark(
        self, circuit: Circuit, batch_size: int = 32, *, seed: int | None = None
    ) -> HPCBenchmarkReport:
        """Benchmark batched statevector execution and return HPCBenchmarkReport."""
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValidationError("batch_size must be a positive integer.")

        n = circuit.num_qubits
        budget = self._state_budget(circuit)
        dim = 1 << n
        param_names = sorted(circuit.parameters)
        blocks, _ = self._batch_plan(
            circuit,
            budget,
            batch_size,
            16 * batch_size * dim,
            reserved_bytes=8 * batch_size * len(param_names),
        )
        if param_names:
            rng = np.random.default_rng(seed)
            bindings_list = [
                {name: float(rng.uniform(-math.pi, math.pi)) for name in param_names}
                for _ in range(batch_size)
            ]
        else:
            bindings_list = [{} for _ in range(batch_size)]

        # Warmup buffer allocation when reuse_buffers is enabled
        if self.config.reuse_buffers:
            _ = self.run_batch(circuit, bindings_list[:1])

        t0 = time.perf_counter()
        _ = self.run_batch(circuit, bindings_list)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)

        flops_per_circuit = 0.0
        for b in blocks:
            k = len(b.qubits)
            if k == 0:
                continue
            if self.config.enable_diagonal_fusion and b.is_diagonal:
                flops_per_circuit += 6.0 * dim
            else:
                flops_per_circuit += 8.0 * (1 << k) * dim
        if flops_per_circuit == 0.0:
            flops_per_circuit = float(dim)

        total_flops = flops_per_circuit * batch_size
        gflops_est = total_flops / (elapsed_s * 1e9)
        backend = "cpu_kernels+fusion" if self._use_c else "numpy+fusion"
        return HPCBenchmarkReport(
            elapsed_ms=elapsed_s * 1000.0,
            throughput_circuits_per_sec=float(batch_size) / elapsed_s,
            gflops_est=gflops_est,
            backend=backend,
            batch_size=batch_size,
            num_qubits=n,
            fused_blocks=len(blocks),
        )

    def _apply_op_batched(
        self,
        state: np.ndarray,
        matrix: np.ndarray,
        qubits: tuple[int, ...],
        n: int,
        *,
        out_buf: np.ndarray | None = None,
        in_place: bool = False,
    ) -> np.ndarray:
        """Apply a (2^k, 2^k) or (rows, 2^k, 2^k) unitary matrix to (rows, 2^n) state."""
        rows, dim = state.shape
        k = len(qubits)
        mat = _as_c128_contig(matrix)
        if mat.ndim == 3 and mat.shape[0] == 1:
            mat = _as_c128_contig(mat[0])

        valid_out = (
            out_buf is not None
            and out_buf.shape == state.shape
            and out_buf.dtype == state.dtype
            and out_buf.flags.c_contiguous
            and out_buf.flags.writeable
            and not np.shares_memory(out_buf, state)
            and not np.shares_memory(out_buf, mat)
        )
        if self._has_2q and k == 2 and dim >= 4:
            target = state if in_place else (out_buf if valid_out else state.copy())
            if target is not state:
                np.copyto(target, state)
            _cpu_kernels.apply_two_qubit_batch(target, mat, qubits[0], qubits[1], True)
            return target
        if self._use_c and k in (1, 2) and dim >= (1 << k):
            out = out_buf if valid_out else np.empty_like(state)
            m0 = 1 << (n - 1 - qubits[0])
            m1 = (1 << (n - 1 - qubits[1])) if k == 2 else 0
            _cpu_kernels.apply(state, mat, out, m0, m1, True)
            return out
        if self._has_3q and k == 3 and dim >= 8:
            out = out_buf if valid_out else np.empty_like(state)
            _cpu_kernels.apply_three_qubit_batch(
                state,
                mat,
                out,
                1 << (n - 1 - qubits[0]),
                1 << (n - 1 - qubits[1]),
                1 << (n - 1 - qubits[2]),
                True,
            )
            return out
        if self._has_4q and k == 4 and dim >= 16:
            target = state if in_place else (out_buf if valid_out else state.copy())
            if target is not state:
                np.copyto(target, state)
            _cpu_kernels.apply_four_qubit_batch(target, mat, *qubits, True)
            return target
        return _apply_numpy_batched(state, mat, qubits, n, out=out_buf if valid_out else None)

    def _get_fixed_gate_and_inverse(self, op_name: str, op_matrix) -> tuple[np.ndarray, np.ndarray]:
        if op_matrix is None:
            with self._cache_lock:
                cached = self._fixed_gate_cache.get(op_name)
            if cached is not None:
                return cached
        matrix = _as_c128_contig(_numpy_gate_matrix(op_name, [], op_matrix))
        inverse = _as_c128_contig(matrix.conj().swapaxes(-1, -2))
        if op_matrix is None:
            with self._cache_lock:
                if len(self._fixed_gate_cache) >= _MAX_CACHE_ENTRIES:
                    self._fixed_gate_cache.clear()
                self._fixed_gate_cache[op_name] = (matrix, inverse)
        return matrix, inverse

    def fuse_and_profile(self, circuit: Circuit, batch_size: int = 1) -> HPCProfileReport:
        """Fuse circuit gates and return fused block count, estimated FLOPs, and working-set
        bytes.
        """
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValidationError("batch_size must be a positive integer.")
        n = circuit.num_qubits
        budget = self._state_budget(circuit)
        dim = 1 << n
        blocks = self._get_fused_blocks(circuit, budget - 5 * dim * 16)
        flops_per_circuit = 0.0
        diag_blocks = 0
        max_mat_bytes = 0
        has_batched_diag = False
        for b in blocks:
            k = len(b.qubits)
            if k == 0:
                continue
            if self.config.enable_diagonal_fusion and b.is_diagonal:
                diag_blocks += 1
                flops_per_circuit += 6.0 * dim
                if getattr(b, "parameters", ()):
                    has_batched_diag = True
            else:
                flops_per_circuit += 8.0 * (1 << k) * dim
                mat_bytes = (
                    (1 << (2 * k)) * 16 * (batch_size if getattr(b, "parameters", ()) else 1)
                )
                if mat_bytes > max_mat_bytes:
                    max_mat_bytes = mat_bytes

        if bool(circuit.global_phase.parameters) or float(circuit.global_phase.evaluate({})) != 0.0:
            flops_per_circuit += 6.0 * dim

        state_and_scratch = 2 * batch_size * dim * 16
        phase_bytes = (batch_size if has_batched_diag else 1) * dim * 16 if diag_blocks > 0 else 0
        working_set_bytes = int(state_and_scratch + phase_bytes + max_mat_bytes)
        original_gates = sum(1 for op in circuit.operations if op.name != "barrier")
        return HPCProfileReport(
            fused_blocks=len(blocks),
            estimated_flops=float(flops_per_circuit * batch_size),
            working_set_bytes=working_set_bytes,
            original_gates=original_gates,
            diagonal_blocks=diag_blocks,
            num_qubits=n,
        )

    def vjp_batch(
        self,
        circuit: Circuit,
        bindings_list: Sequence[Mapping[str, object]] | Mapping[str, object] | None,
        observables,
        cotangents_list,
        *,
        parameters: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Compute batched adjoint VJP gradients matching openqml.autodiff.adjoint_vjp."""
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        budget = self._state_budget(circuit)

        batch_size, col_dict = _normalize_bindings_batch(circuit, bindings_list)
        single_obs = isinstance(
            observables, (str, PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        )
        if single_obs:
            obs_norm = (PauliString(observables) if isinstance(observables, str) else observables,)
        else:
            obs_norm = tuple(PauliString(o) if isinstance(o, str) else o for o in observables)
        obs = _observables(obs_norm, n, label="HPCBatchVJP")
        names = _names(parameters, circuit.parameters)

        cot_arr = np.asarray(cotangents_list)
        if single_obs and cot_arr.ndim == 1 and cot_arr.shape == (batch_size,):
            cot_arr = cot_arr[:, None]
        values = _real_array(cot_arr, (batch_size, len(obs)), "Cotangents")

        positions = {name: i for i, name in enumerate(names)}
        derivatives = tuple(
            tuple(
                (
                    index,
                    tuple(
                        (positions[name], angle.derivative(name))
                        for name in sorted(angle.parameters & positions.keys())
                    ),
                )
                for index, angle in enumerate(op.params)
                if angle.parameters & positions.keys()
            )
            for op in circuit.operations
        )

        if batch_size > 0:
            gp_val = circuit.global_phase.evaluate(col_dict)
            if not np.all(np.isfinite(gp_val)):
                raise ValidationError("Circuit global_phase evaluated to a non-finite value.")
            seen_exprs: set[int] = set()
            for op in circuit.operations:
                for angle in op.params:
                    key = id(angle)
                    if key not in seen_exprs:
                        seen_exprs.add(key)
                        val = angle.evaluate(col_dict)
                        if not np.all(np.isfinite(val)):
                            raise ValidationError(
                                "Circuit gate parameter evaluated to a non-finite value."
                            )

        output_bytes = 8 * batch_size * len(names)
        reserved_bytes = values.nbytes + sum(v.nbytes for v in col_dict.values())
        if output_bytes + reserved_bytes > budget:
            raise ResourceError("HPCBatchSimulator VJP inputs and output exceed the memory budget.")
        if batch_size == 0 or not any(derivatives):
            return np.zeros((batch_size, len(names)), dtype=np.float64)
        blocks, chunk = self._batch_plan(
            circuit,
            budget,
            batch_size,
            output_bytes,
            reserved_bytes=reserved_bytes,
            state_buffers=8,
            readout_row_bytes=8 * (len(obs) + len(names)),
        )
        result = np.zeros((batch_size, len(names)), dtype=np.float64)

        first_param_op = next(i for i, d in enumerate(derivatives) if d)
        active_ops = circuit.operations[first_param_op:]
        active_derivs = derivatives[first_param_op:]
        num_active_ops = len(active_ops)

        ops = self._ops
        dim = 1 << n

        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            chunk_cot = values[start:end]
            active_local = np.flatnonzero(np.any(chunk_cot != 0.0, axis=-1))
            if active_local.size == 0:
                continue

            all_active = active_local.size == (end - start)
            if all_active:
                row_sel = slice(start, end)
                sub_cols = {k: v[start:end] for k, v in col_dict.items()}
                sub_cot = chunk_cot
                n_active = end - start
            else:
                indices = active_local + start
                row_sel = indices
                sub_cols = {k: v[indices] for k, v in col_dict.items()}
                sub_cot = values[indices]
                n_active = len(indices)

            # Forward pass via fused HPCBatchSimulator chunk; copy into reusable VJP state buffer
            fwd_state = self._run_chunk(circuit, blocks, sub_cols, n_active)
            state, scratch = self._get_vjp_buffers(n_active, dim)
            np.copyto(state, fwd_state)
            costate = _as_c128_contig(_costate(state, obs, sub_cot))

            # Reverse adjoint sweep stopping at the earliest differentiated operation
            for rev_step, (op, angles) in enumerate(
                zip(reversed(active_ops), reversed(active_derivs), strict=True)
            ):
                op_name = op.name
                if op_name == "barrier":
                    continue
                is_last_rev = rev_step == num_active_ops - 1

                if not op.params:
                    if op_name == "cz" and not angles:
                        if self._has_cz:
                            m0 = 1 << (n - 1 - op.qubits[0])
                            m1 = 1 << (n - 1 - op.qubits[1])
                            _cpu_kernels.apply_cz(state, m0, m1, True)
                            if not is_last_rev:
                                _cpu_kernels.apply_cz(costate, m0, m1, True)
                        else:
                            _apply_cz_inplace_numpy(state, op.qubits[0], op.qubits[1], n)
                            if not is_last_rev:
                                _apply_cz_inplace_numpy(costate, op.qubits[0], op.qubits[1], n)
                        continue
                    matrix, inverse = self._get_fixed_gate_and_inverse(op_name, op.matrix)
                    params = ()
                else:
                    params = [p.evaluate(sub_cols) for p in op.params]
                    if op_name == "rz":
                        ang = params[0]
                        neg_ang = (
                            -float(ang)
                            if np.ndim(ang) == 0
                            else _as_f64_contig(-np.asarray(ang, dtype=np.float64))
                        )
                        if self._has_rz:
                            m0 = 1 << (n - 1 - op.qubits[0])
                            _cpu_kernels.apply_rz(state, m0, neg_ang, True)
                        else:
                            _apply_rz_inplace_numpy(state, op.qubits[0], neg_ang, n)
                        if angles:
                            matrix = _numpy_gate_matrix(op_name, params, op.matrix)
                            local_grad = matrix_cotangent(state, costate, op.qubits, n, ops).conj()
                            for index, coefficients in angles:
                                deriv = _derivative_matrix(op_name, params, index, matrix)
                                local = 2.0 * np.real(
                                    np.einsum("...ij,...ij->...", local_grad, deriv)
                                )
                                for pos, coeff_expr in coefficients:
                                    result[row_sel, pos] += local * np.asarray(
                                        coeff_expr.evaluate(sub_cols), dtype=np.float64
                                    )
                        if not is_last_rev:
                            if self._has_rz:
                                _cpu_kernels.apply_rz(costate, m0, neg_ang, True)
                            else:
                                _apply_rz_inplace_numpy(costate, op.qubits[0], neg_ang, n)
                        continue
                    if op_name == "rzz":
                        ang = params[0]
                        neg_ang = (
                            -float(ang)
                            if np.ndim(ang) == 0
                            else _as_f64_contig(-np.asarray(ang, dtype=np.float64))
                        )
                        if self._has_rzz:
                            m0 = 1 << (n - 1 - op.qubits[0])
                            m1 = 1 << (n - 1 - op.qubits[1])
                            _cpu_kernels.apply_rzz(state, m0, m1, neg_ang, True)
                        else:
                            _apply_rzz_inplace_numpy(state, op.qubits[0], op.qubits[1], neg_ang, n)
                        if angles:
                            matrix = _numpy_gate_matrix(op_name, params, op.matrix)
                            local_grad = matrix_cotangent(state, costate, op.qubits, n, ops).conj()
                            for index, coefficients in angles:
                                deriv = _derivative_matrix(op_name, params, index, matrix)
                                local = 2.0 * np.real(
                                    np.einsum("...ij,...ij->...", local_grad, deriv)
                                )
                                for pos, coeff_expr in coefficients:
                                    result[row_sel, pos] += local * np.asarray(
                                        coeff_expr.evaluate(sub_cols), dtype=np.float64
                                    )
                        if not is_last_rev:
                            if self._has_rzz:
                                _cpu_kernels.apply_rzz(costate, m0, m1, neg_ang, True)
                            else:
                                _apply_rzz_inplace_numpy(
                                    costate, op.qubits[0], op.qubits[1], neg_ang, n
                                )
                        continue

                    matrix = _numpy_gate_matrix(op_name, params, op.matrix)
                    inverse = _as_c128_contig(matrix.conj().swapaxes(-1, -2))
                    if inverse.ndim == 3 and inverse.shape[0] == 1:
                        inverse = _as_c128_contig(inverse[0])

                before = self._apply_op_batched(
                    state, inverse, op.qubits, n, out_buf=scratch, in_place=True
                )
                if before is scratch:
                    state, scratch = scratch, state
                else:
                    state = before

                if angles:
                    local_grad = matrix_cotangent(state, costate, op.qubits, n, ops).conj()
                    for index, coefficients in angles:
                        deriv = _derivative_matrix(op_name, params, index, matrix)
                        local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, deriv))
                        for pos, coeff_expr in coefficients:
                            result[row_sel, pos] += local * np.asarray(
                                coeff_expr.evaluate(sub_cols), dtype=np.float64
                            )

                if not is_last_rev:
                    next_costate = self._apply_op_batched(
                        costate, inverse, op.qubits, n, out_buf=scratch, in_place=True
                    )
                    if next_costate is scratch:
                        costate, scratch = scratch, costate
                    else:
                        costate = next_costate

        if not np.isfinite(result).all():
            raise ValidationError("HPCBatchSimulator VJP derivatives exceed finite real precision.")
        return result
