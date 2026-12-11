"""High-performance batched statevector simulator with buffer reuse and C99/fusion acceleration."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..autodiff._common import _names, _observables, _real_array
from ..autodiff.adjoint import _costate, _derivative_matrix
from ..errors import ValidationError
from ..ir.core import Circuit, _require_circuit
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
from ._fusion import FixedMatrix, FusedGateBlock, embed_numpy_nd, fuse_circuit_gates
from .dense import _apply_numpy, _gate_matrix, _numpy_pauli_expectation, _TensorOps
from .distributed_state import _require_unitary_circuit

try:
    from . import _cpu_kernels
except ImportError:  # pragma: no cover - optional C extension
    _cpu_kernels = None

_MAX_CACHE_ENTRIES = 256


def _as_c128_contig(arr: np.ndarray) -> np.ndarray:
    """Fast-path contiguous complex128 view without copying when already contiguous."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.complex128 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.complex128)


def _as_f64_contig(arr: np.ndarray) -> np.ndarray:
    """Fast-path contiguous float64 view without copying when already contiguous."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass(frozen=True)
class HPCBatchConfig:
    """Configuration for HPCBatchSimulator."""

    max_fused_qubits: int = 3
    use_cpu_kernels: bool = True
    reuse_buffers: bool = True
    enable_diagonal_fusion: bool = True
    chunk_size: int | None = None
    max_qubits: int = 26

    def __post_init__(self) -> None:
        if self.max_fused_qubits not in (2, 3, 4):
            raise ValidationError("max_fused_qubits must be 2, 3, or 4.")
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
        if (
            not isinstance(self.max_qubits, int)
            or isinstance(self.max_qubits, bool)
            or self.max_qubits < 1
        ):
            raise ValidationError("max_qubits must be >= 1.")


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
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                raise ValidationError(
                    f"Parameter {name!r} at bindings_list[{idx}] must be a real scalar."
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValidationError(f"Parameter {name!r} at bindings_list[{idx}] must be finite.")
            columns[name][idx] = fval

    return batch_size, columns


def _apply_numpy_batched(
    state: np.ndarray,
    matrix: np.ndarray,
    qubits: tuple[int, ...],
    num_qubits: int,
) -> np.ndarray:
    """Apply a (2**k, 2**k) or (rows, 2**k, 2**k) matrix to (rows, 2**n) state."""
    if len(qubits) in (1, 2):
        return _apply_numpy(state, matrix, qubits, num_qubits)
    rows = state.shape[0]
    k = len(qubits)
    psi = state.reshape((rows,) + (2,) * num_qubits)
    axes = (
        (0,)
        + tuple(1 + q for q in qubits)
        + tuple(1 + q for q in range(num_qubits) if q not in qubits)
    )
    inv_axes = np.argsort(axes)
    perm = np.transpose(psi, axes).reshape(rows, 1 << k, -1)
    out_perm = matrix @ perm if matrix.ndim == 2 else np.matmul(matrix, perm)
    return _as_c128_contig(
        np.transpose(out_perm.reshape((rows,) + (2,) * num_qubits), inv_axes).reshape(
            rows, 1 << num_qubits
        )
    )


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
        self._fixed_block_mat_cache: dict[int, tuple[FusedGateBlock, np.ndarray]] = {}
        self._fixed_block_diag_cache: dict[int, tuple[FusedGateBlock, np.ndarray]] = {}
        self._fixed_gate_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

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

    def _get_fused_blocks(self, circuit: Circuit) -> tuple[FusedGateBlock, ...]:
        n = circuit.num_qubits
        key = (circuit.operations, n, self.config.max_fused_qubits)
        try:
            with self._cache_lock:
                cached = self._fusion_cache.get(key)
        except TypeError:
            cached = None
            key = None
        if cached is not None:
            return cached
        blocks = fuse_circuit_gates(
            circuit.operations,
            n,
            max_fused_qubits=self.config.max_fused_qubits,
            fold_constants=True,
        )
        if key is not None:
            with self._cache_lock:
                if len(self._fusion_cache) >= _MAX_CACHE_ENTRIES:
                    self._fusion_cache.clear()
                self._fusion_cache[key] = blocks
        return blocks

    def _get_state_buffers(self, rows: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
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
        if not block.parameters:
            with self._cache_lock:
                entry = self._fixed_block_mat_cache.get(id(block))
            if entry is not None and entry[0] is block:
                return entry[1]

        combined: np.ndarray | None = None
        for piece in block.pieces:
            if isinstance(piece, FixedMatrix):
                mat = np.asarray(piece.values, dtype=np.complex128)
            else:
                params = [p.evaluate(col_dict) for p in piece.params]
                mat = np.asarray(
                    _gate_matrix(piece.name, params, ops, piece.matrix), dtype=np.complex128
                )
                if piece.qubits != block.qubits:
                    mat = embed_numpy_nd(mat, piece.qubits, block.qubits)
            if combined is None:
                combined = mat
            else:
                combined = (
                    mat @ combined
                    if (combined.ndim == 2 and mat.ndim == 2)
                    else np.matmul(mat, combined)
                )
        assert combined is not None
        out = _as_c128_contig(combined)
        if not block.parameters:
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
        if not block.parameters:
            with self._cache_lock:
                entry = self._fixed_block_diag_cache.get(id(block))
            if entry is not None and entry[0] is block:
                return entry[1]

        k = len(block.qubits)
        pos_map = {q: i for i, q in enumerate(block.qubits)}
        diag: np.ndarray | None = None

        for piece in block.pieces:
            if isinstance(piece, FixedMatrix):
                d = np.diag(np.asarray(piece.values, dtype=np.complex128))
                piece_qubits = block.qubits
            else:
                params = [p.evaluate(col_dict) for p in piece.params]
                mat = np.asarray(
                    _gate_matrix(piece.name, params, ops, piece.matrix), dtype=np.complex128
                )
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
        if not block.parameters:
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
        # Fast-path single native diagonal gates directly in C99 without materializing full 2^n
        # phase arrays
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

        rows, dim = state.shape
        diag = self._block_diagonal(block, col_dict, ops)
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

        if self._has_diag_phase:
            phases_re, phases_im = self._get_phase_buffers(rows, dim, batched)
            np.copyto(phases_re, full_diag.real)
            np.copyto(phases_im, full_diag.imag)
            _cpu_kernels.apply_diagonal_phase_batch(state, phases_re, phases_im, True)
            return state
        state *= full_diag
        return state

    def _run_chunk(
        self,
        circuit: Circuit,
        blocks: tuple[FusedGateBlock, ...],
        col_dict: dict[str, np.ndarray],
        rows: int,
    ) -> np.ndarray:
        n = circuit.num_qubits
        dim = 1 << n
        ops = self._ops
        state, scratch = self._get_state_buffers(rows, dim)
        if rows == 0:
            return state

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
                out = _apply_numpy_batched(state, mat, block.qubits, n)
                if self.config.reuse_buffers:
                    np.copyto(scratch, out)
                    state, scratch = scratch, state
                else:
                    state = out

        gp = circuit.global_phase.evaluate(col_dict)
        if np.ndim(gp) == 0:
            gpf = float(gp)
            if gpf != 0.0:
                state *= np.exp(1j * gpf)
        else:
            state *= np.exp(1j * np.asarray(gp, dtype=np.float64))[:, None]

        return state

    def _compute_expectations(
        self,
        state: np.ndarray,
        observables,
        n: int,
    ) -> np.ndarray:
        single = isinstance(
            observables, (str, PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        )
        obs_list = (observables,) if single else tuple(observables)
        if not obs_list:
            raise ValidationError("At least one observable is required.")
        obs_norm = tuple(PauliString(o) if isinstance(o, str) else o for o in obs_list)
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

        rows = state.shape[0]
        if rows == 0:
            return (
                np.empty((0,), dtype=np.float64)
                if single
                else np.empty((0, num_obs), dtype=np.float64)
            )

        result = np.zeros((rows, num_obs), dtype=np.float64)

        if z_words:
            num_z = len(z_words)
            if self._has_z_exp and n <= 63:
                masks = np.empty((num_z,), dtype=np.uint64)
                for idx, w in enumerate(z_words):
                    m = 0
                    for q, p in enumerate(w):
                        if p == "Z":
                            m |= 1 << (n - 1 - q)
                    masks[idx] = m
                z_out = self._get_exp_buffer(rows, num_z)
                _cpu_kernels.expectation_pauli_z_batch(state, masks, z_out, True)
            else:
                z_out = self._get_exp_buffer(rows, num_z)
                for idx, w in enumerate(z_words):
                    z_out[:, idx] = np.asarray(_numpy_pauli_expectation(state, w), dtype=np.float64)

            if num_z == 1 and len(z_entries) == 1:
                _, j, coeff = z_entries[0]
                result[:, j] += coeff * z_out[:, 0]
            else:
                z_weights = np.zeros((num_z, num_obs), dtype=np.float64)
                for idx, j, coeff in z_entries:
                    z_weights[idx, j] += coeff
                result += z_out @ z_weights

        if xyz_words:
            num_xyz = len(xyz_words)
            if self._has_pauli_exp and n <= 63:
                flips = np.empty((num_xyz,), dtype=np.uint64)
                signs = np.empty((num_xyz,), dtype=np.uint64)
                y_cnts = np.empty((num_xyz,), dtype=np.uint32)
                for idx, w in enumerate(xyz_words):
                    f, s = _masks(w[::-1])
                    flips[idx] = f
                    signs[idx] = s
                    y_cnts[idx] = w.count("Y")
                xyz_out = self._get_exp_buffer(rows, num_xyz)
                _cpu_kernels.pauli_expectation_batch(state, flips, signs, y_cnts, xyz_out, True)
            else:
                xyz_out = self._get_exp_buffer(rows, num_xyz)
                for idx, w in enumerate(xyz_words):
                    xyz_out[:, idx] = np.asarray(
                        _numpy_pauli_expectation(state, w), dtype=np.float64
                    )

            if num_xyz == 1 and len(xyz_entries) == 1:
                _, j, coeff = xyz_entries[0]
                result[:, j] += coeff * xyz_out[:, 0]
            else:
                xyz_weights = np.zeros((num_xyz, num_obs), dtype=np.float64)
                for idx, j, coeff in xyz_entries:
                    xyz_weights[idx, j] += coeff
                result += xyz_out @ xyz_weights

        return result[:, 0] if single else result

    def run_batch(
        self,
        circuit: Circuit,
        bindings_list: Sequence[Mapping[str, object]] | None,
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
        if n > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {n} qubits, exceeding max_qubits={self.config.max_qubits}."
            )

        batch_size, col_dict = _normalize_bindings_batch(circuit, bindings_list)
        blocks = self._get_fused_blocks(circuit)

        chunk = (
            batch_size
            if self.config.chunk_size is None
            else min(batch_size, self.config.chunk_size)
        )
        if chunk == batch_size:
            state = self._run_chunk(circuit, blocks, col_dict, batch_size)
            if observables is None:
                return state.copy() if self.config.reuse_buffers else state
            return self._compute_expectations(state, observables, n)

        outputs = []
        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            sub_cols = {k: v[start:end] for k, v in col_dict.items()}
            state = self._run_chunk(circuit, blocks, sub_cols, end - start)
            if observables is None:
                outputs.append(state.copy() if self.config.reuse_buffers else state)
            else:
                outputs.append(self._compute_expectations(state, observables, n))
        return np.concatenate(outputs, axis=0)

    def benchmark(self, circuit: Circuit, batch_size: int = 32) -> HPCBenchmarkReport:
        """Benchmark batched statevector execution and return HPCBenchmarkReport."""
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValidationError("batch_size must be a positive integer.")

        n = circuit.num_qubits
        dim = 1 << n
        param_names = sorted(circuit.parameters)
        if param_names:
            rng = np.random.default_rng(2026)
            bindings_list = [
                {name: float(rng.uniform(-math.pi, math.pi)) for name in param_names}
                for _ in range(batch_size)
            ]
        else:
            bindings_list = [{} for _ in range(batch_size)]

        blocks = self._get_fused_blocks(circuit)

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
        return _apply_numpy_batched(state, mat, qubits, n)

    def _get_fixed_gate_and_inverse(self, op_name: str, op_matrix) -> tuple[np.ndarray, np.ndarray]:
        if op_matrix is None:
            with self._cache_lock:
                cached = self._fixed_gate_cache.get(op_name)
            if cached is not None:
                return cached
        matrix = _as_c128_contig(
            np.asarray(_gate_matrix(op_name, [], self._ops, op_matrix), dtype=np.complex128)
        )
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
        if n > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {n} qubits, exceeding max_qubits={self.config.max_qubits}."
            )
        dim = 1 << n
        blocks = self._get_fused_blocks(circuit)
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
        bindings_list: Sequence[Mapping[str, object]] | None,
        observables,
        cotangents_list,
        *,
        parameters: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Compute batched adjoint VJP gradients matching openqml.autodiff.adjoint_vjp."""
        _require_circuit(circuit)
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        if n > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {n} qubits, exceeding max_qubits={self.config.max_qubits}."
            )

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

        result = np.zeros((batch_size, len(names)), dtype=np.float64)
        if batch_size == 0 or not any(derivatives):
            return result

        blocks = self._get_fused_blocks(circuit)
        ops = self._ops
        dim = 1 << n
        chunk = (
            batch_size
            if self.config.chunk_size is None
            else min(batch_size, self.config.chunk_size)
        )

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

            # Reverse adjoint sweep reusing scratch buffers and in-place C99 kernels
            for op, angles in zip(reversed(circuit.operations), reversed(derivatives), strict=True):
                op_name = op.name
                if op_name == "barrier":
                    continue

                if not op.params:
                    if op_name == "cz" and self._has_cz and not angles:
                        m0 = 1 << (n - 1 - op.qubits[0])
                        m1 = 1 << (n - 1 - op.qubits[1])
                        _cpu_kernels.apply_cz(state, m0, m1, True)
                        _cpu_kernels.apply_cz(costate, m0, m1, True)
                        continue
                    matrix, inverse = self._get_fixed_gate_and_inverse(op_name, op.matrix)
                    params = ()
                else:
                    params = [p.evaluate(sub_cols) for p in op.params]
                    if op_name == "rz" and self._has_rz:
                        ang = params[0]
                        neg_ang = (
                            -float(ang)
                            if np.ndim(ang) == 0
                            else _as_f64_contig(-np.asarray(ang, dtype=np.float64))
                        )
                        m0 = 1 << (n - 1 - op.qubits[0])
                        _cpu_kernels.apply_rz(state, m0, neg_ang, True)
                        if angles:
                            matrix = np.asarray(
                                _gate_matrix(op_name, params, ops, op.matrix), dtype=np.complex128
                            )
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
                        _cpu_kernels.apply_rz(costate, m0, neg_ang, True)
                        continue
                    if op_name == "rzz" and self._has_rzz:
                        ang = params[0]
                        neg_ang = (
                            -float(ang)
                            if np.ndim(ang) == 0
                            else _as_f64_contig(-np.asarray(ang, dtype=np.float64))
                        )
                        m0 = 1 << (n - 1 - op.qubits[0])
                        m1 = 1 << (n - 1 - op.qubits[1])
                        _cpu_kernels.apply_rzz(state, m0, m1, neg_ang, True)
                        if angles:
                            matrix = np.asarray(
                                _gate_matrix(op_name, params, ops, op.matrix), dtype=np.complex128
                            )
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
                        _cpu_kernels.apply_rzz(costate, m0, m1, neg_ang, True)
                        continue

                    matrix = np.asarray(
                        _gate_matrix(op_name, params, ops, op.matrix), dtype=np.complex128
                    )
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
