"""Symmetry-protected subspace and checkpointed low-memory statevector simulators."""

from __future__ import annotations

import cmath
import math
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from .._math import _popcount_uint
from ..autodiff._common import _binding_columns, _names, _observables, _real_array
from ..autodiff.adjoint import _costate, _derivative_matrix
from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ._device_ops import matrix_cotangent
from .dense import _apply_matrix, _gate_matrix, _numpy_gate_matrix, _TensorOps

_DIAG_1Q_GATES = frozenset({"id", "i", "z", "s", "sdg", "t", "tdg", "rz", "p"})
_DIAG_2Q_GATES = frozenset({"cz", "cp", "rzz"})
_HOP_2Q_GATES = frozenset({"swap", "iswap"})
_FAST_SUBSPACE_GATES = _DIAG_1Q_GATES | _DIAG_2Q_GATES | _HOP_2Q_GATES | {"barrier"}
_UNSET = object()

_U1_FORBIDDEN_2Q_R = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3], dtype=np.intp)
_U1_FORBIDDEN_2Q_C = np.array([1, 2, 3, 0, 3, 0, 3, 0, 1, 2], dtype=np.intp)

_BYTE_VALS = np.arange(256, dtype=np.uint16)
_IS_LITTLE_ENDIAN = sys.byteorder == "little"

_MAX_SECTOR_CACHE_ENTRIES = 32
_MAX_SECTOR_CACHE_BYTES = 128 * 2**20
_MAX_SECTOR_AUX_BYTES = 32 * 2**20
_MAX_OBS_CACHE_PER_SECTOR = 64
_MAX_CACHED_OBS_NNZ = 4_000_000
_CSR_MIN_NNZ = 512
_CSR_EAGER_MAX_NNZ = 200_000

_T_PHASE = cmath.exp(1j * math.pi / 4.0)
_TDG_PHASE = cmath.exp(-1j * math.pi / 4.0)


def _int_to_words(val: int, n_words: int) -> np.ndarray:
    """Split a non-negative Python int into a 1D (n_words,) uint64 array (word 0 = LSB)."""
    out = np.zeros(n_words, dtype=np.uint64)
    mask64 = (1 << 64) - 1
    for w in range(n_words):
        out[w] = (val >> (64 * w)) & mask64
    return out


def _bit_is_set(basis: np.ndarray, n: int, q: int) -> np.ndarray:
    """Return 1D boolean mask where qubit q (MSB=0) is 1 in 1D or 2D uint64 basis."""
    pos = n - 1 - q
    if basis.ndim == 1:
        return (basis & np.uint64(1 << pos)) != 0
    return (basis[:, pos >> 6] & np.uint64(1 << (pos & 63))) != 0


def _parity_u64(x: np.ndarray, mask: int) -> np.ndarray:
    """Return boolean parity (True if odd) of (x & mask) for 1D or 2D uint64 array x."""
    if x.ndim == 1:
        masked = x & np.uint64(mask)
        return (_popcount_uint(masked) & np.uint64(1)) != 0
    acc = np.zeros(x.shape[0], dtype=np.uint8)
    mask64 = (1 << 64) - 1
    for w in range(x.shape[1]):
        mw = (mask >> (64 * w)) & mask64
        if mw:
            acc ^= (_popcount_uint(x[:, w] & np.uint64(mw)) & np.uint64(1)).astype(
                np.uint8, copy=False
            )
    return acc != 0


def _pascal_table(n: int, k: int) -> np.ndarray:
    """Precompute binomial coefficients C[m, r] for 0 <= m <= n, 0 <= r <= k + 1."""
    max_c = math.comb(n, min(k + 1, n // 2)) if n > 0 else 1
    dtype = np.int64 if max_c < (1 << 62) else object
    table = np.zeros((n + 1, k + 2), dtype=dtype)
    table[:, 0] = 1
    for m in range(1, n + 1):
        limit = min(m, k + 1)
        for r in range(1, limit + 1):
            table[m, r] = table[m - 1, r - 1] + table[m - 1, r]
    return table


def _build_subspace_basis_mw(n: int, k: int) -> np.ndarray:
    """Build sorted 2D (C(n, k), n_words) uint64 basis for n > 64 via Pascal DP."""
    n_words = (n + 63) >> 6
    if k == 0:
        return np.zeros((1, n_words), dtype=np.uint64)
    if k == n:
        return _int_to_words((1 << n) - 1, n_words)[None, :]
    if k == 1:
        arr = np.zeros((n, n_words), dtype=np.uint64)
        pos = np.arange(n, dtype=np.intp)
        arr[pos, pos >> 6] = np.uint64(1) << (pos & 63).astype(np.uint64)
        return arr
    if k > n - k:
        comp = _build_subspace_basis_mw(n, n - k)
        full_words = _int_to_words((1 << n) - 1, n_words)
        return np.ascontiguousarray((full_words[None, :] ^ comp)[::-1])

    dp: dict[int, np.ndarray] = {
        0: np.zeros((1, n_words), dtype=np.uint64),
        1: np.zeros((1, n_words), dtype=np.uint64),
    }
    dp[1][0, 0] = np.uint64(1)
    for m in range(2, n + 1):
        w_idx = (m - 1) >> 6
        bit_val = np.uint64(1 << ((m - 1) & 63))
        r_min = max(0, k - (n - m))
        r_max = min(m, k)
        next_dp: dict[int, np.ndarray] = {}
        for r in range(r_min, r_max + 1):
            if r == 0:
                next_dp[0] = np.zeros((1, n_words), dtype=np.uint64)
            elif r == m:
                next_dp[m] = _int_to_words((1 << m) - 1, n_words)[None, :]
            else:
                lo = dp[r]
                hi = dp[r - 1]
                a = lo.shape[0]
                arr = np.empty((a + hi.shape[0], n_words), dtype=np.uint64)
                arr[:a] = lo
                arr[a:] = hi
                arr[a:, w_idx] |= bit_val
                next_dp[r] = arr
        dp = next_dp
    return dp[k]


def _build_subspace_basis(n: int, k: int) -> np.ndarray:
    """Build sorted uint64 basis integers of length C(n, k) via vectorized Pascal DP."""
    if n > 64:
        return _build_subspace_basis_mw(n, k)
    if k == 0:
        return np.zeros(1, dtype=np.uint64)
    if k == n:
        return np.array([(1 << n) - 1], dtype=np.uint64)
    if k == 1:
        return np.uint64(1) << np.arange(n, dtype=np.uint64)
    if k == n - 1:
        full_mask = np.uint64((1 << n) - 1)
        return full_mask ^ (np.uint64(1) << np.arange(n - 1, -1, -1, dtype=np.uint64))
    if k > n - k:
        comp = _build_subspace_basis(n, n - k)
        full_mask = np.uint64((1 << n) - 1)
        return np.ascontiguousarray((full_mask ^ comp)[::-1])

    # Bottom-up Pascal construction maintains strictly ascending uint64 order:
    # basis(m, r) = concat(basis(m-1, r), basis(m-1, r-1) | (1 << (m-1))).
    dp: dict[int, np.ndarray] = {
        0: np.zeros(1, dtype=np.uint64),
        1: np.ones(1, dtype=np.uint64),
    }
    for m in range(2, n + 1):
        bit = np.uint64(1 << (m - 1))
        r_min = max(0, k - (n - m))
        r_max = min(m, k)
        next_dp: dict[int, np.ndarray] = {}
        for r in range(r_min, r_max + 1):
            if r == 0:
                next_dp[0] = np.zeros(1, dtype=np.uint64)
            elif r == m:
                next_dp[m] = np.array([(1 << m) - 1], dtype=np.uint64)
            else:
                lo = dp[r]
                hi = dp[r - 1]
                a = lo.size
                arr = np.empty(a + hi.size, dtype=np.uint64)
                arr[:a] = lo
                np.bitwise_or(hi, bit, out=arr[a:])
                next_dp[r] = arr
        dp = next_dp
    return dp[k]


def _combinadic_rank(states: np.ndarray, pascal: np.ndarray, k: int) -> np.ndarray:
    """Map 1D/2D uint64 states of Hamming weight k to lexicographical rank in [0, C(n, k))."""
    if states.ndim == 2:
        n_rows, n_words = states.shape
        if k == 0:
            return np.zeros(n_rows, dtype=np.int64)
        if pascal.dtype == np.int64:
            try:
                from . import _cpu_kernels

                fn = getattr(_cpu_kernels, "combinadic_rank_mw", None)
                if fn is not None:
                    raw = fn(
                        np.ascontiguousarray(states, dtype=np.uint64),
                        np.ascontiguousarray(pascal, dtype=np.int64),
                        int(k),
                    )
                    return np.frombuffer(raw, dtype=np.int64).copy()
            except Exception:
                pass
        ranks_dtype = object if pascal.dtype == object else np.int64
        ranks = np.zeros(n_rows, dtype=ranks_dtype)
        rank_j = np.ones(n_rows, dtype=np.int64)
        shift52 = np.uint64(52)
        bias = np.uint64(1023)
        one = np.uint64(1)
        for w in range(n_words):
            rem_w = states[:, w].copy()
            base_bit = 64 * w
            while True:
                nz = np.flatnonzero(rem_w)
                if nz.size == 0:
                    break
                cur = rem_w[nz]
                lsb = cur & (~cur + one)
                bit_pos = ((lsb.astype(np.float64).view(np.uint64) >> shift52) - bias).astype(
                    np.int64, copy=False
                ) + base_bit
                ranks[nz] += pascal[bit_pos, rank_j[nz]]
                rank_j[nz] += 1
                rem_w[nz] = cur ^ lsb
        return ranks
    if k == 0:
        return np.zeros(states.shape, dtype=np.int64)
    if k == 1:
        bit_pos = (states.astype(np.float64).view(np.uint64) >> np.uint64(52)) - np.uint64(1023)
        return bit_pos.astype(np.int64, copy=False)
    ranks = np.zeros(states.shape, dtype=np.int64)
    rem = states.copy()
    shift52 = np.uint64(52)
    bias = np.uint64(1023)
    one = np.uint64(1)
    for j in range(1, k + 1):
        lsb = rem & (~rem + one)
        # Every power of two 2^b (0 <= b <= 63) is exact in IEEE-754 float64.
        bit_pos = (lsb.astype(np.float64).view(np.uint64) >> shift52) - bias
        ranks += pascal[bit_pos, j]
        rem ^= lsb
    return ranks


class _CompiledObservable:
    """Precomputed subspace representation of a Pauli/Hamiltonian observable."""

    __slots__ = (
        "dim",
        "const_offset",
        "diag_vec",
        "all_src",
        "all_dst",
        "all_w",
        "is_real",
        "_csr",
        "_eval_count",
    )

    def __init__(
        self,
        dim: int,
        const_offset: float,
        diag_vec: np.ndarray | None,
        all_src: np.ndarray | None,
        all_dst: np.ndarray | None,
        all_w: np.ndarray | None,
        is_real: bool,
    ) -> None:
        self.dim = dim
        self.const_offset = const_offset
        self.diag_vec = diag_vec
        self.all_src = all_src
        self.all_dst = all_dst
        self.all_w = all_w
        self.is_real = is_real
        self._csr = None
        self._eval_count = 0


def _sector_storage(n: int, k: int, dim: int) -> tuple[int, int]:
    """Estimate basis and particle/hole ranking table storage in bytes."""
    basis_bytes = dim * 8 * max(1, (n + 63) // 64)
    rank_weight = min(k, n - k)
    if not rank_weight:
        return basis_bytes, 8
    max_c = math.comb(n, min(rank_weight + 1, n // 2))
    entry_bytes = 8 if max_c < (1 << 62) else 8 + sys.getsizeof(max_c)
    return basis_bytes, (n + 1) * (rank_weight + 2) * entry_bytes


def _require_workspace(required: int, budget: int, label: str) -> None:
    if required > budget:
        raise ResourceError(
            f"{label} requires at least {required} bytes of modeled workspace; "
            f"memory budget is {budget} bytes."
        )


class _SubspaceSector:
    """Cached basis, Pascal table, byte slices, and index maps for a fixed (n, k) sector."""

    __slots__ = (
        "n",
        "k",
        "dim",
        "idx_dtype",
        "basis",
        "pascal",
        "rank_weight",
        "resident_bytes",
        "cache_limit",
        "cache_bytes",
        "_idx1_cache",
        "_idx0_cache",
        "_byte_cache",
        "_pair_hop_cache",
        "_pair_11_cache",
        "_pair_00_cache",
        "_obs_cache",
        "_lock",
    )

    def __init__(self, n: int, k: int, cache_limit: int = _MAX_SECTOR_AUX_BYTES) -> None:
        self.n = n
        self.k = k
        self.basis = _build_subspace_basis(n, k)
        self.basis.setflags(write=False)
        self.dim = int(self.basis.shape[0])
        self.idx_dtype = np.int32 if self.dim < (1 << 31) else np.int64
        self.rank_weight = min(k, n - k)
        self.pascal = (
            _pascal_table(n, self.rank_weight)
            if self.rank_weight
            else np.zeros((1, 1), dtype=np.int64)
        )
        self.resident_bytes = sum(_sector_storage(n, k, self.dim))
        self.cache_limit = cache_limit
        self.cache_bytes = 0
        self.pascal.setflags(write=False)
        self._idx1_cache: dict[int, np.ndarray] = {}
        self._idx0_cache: dict[int, np.ndarray] = {}
        self._byte_cache: dict[int, np.ndarray] = {}
        self._pair_hop_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._pair_11_cache: dict[tuple[int, int], np.ndarray] = {}
        self._pair_00_cache: dict[tuple[int, int], np.ndarray] = {}
        self._obs_cache: dict[object, _CompiledObservable] = {}
        self._lock = threading.RLock()

    def rank(self, states: np.ndarray) -> np.ndarray:
        if not self.rank_weight:
            return np.zeros(states.shape[0], dtype=np.int64)
        if self.k == self.rank_weight:
            return _combinadic_rank(states, self.pascal, self.rank_weight)
        full_mask = (1 << self.n) - 1
        if states.ndim == 1:
            holes = states ^ np.uint64(full_mask)
        else:
            holes = states ^ _int_to_words(full_mask, states.shape[1])
        return self.dim - 1 - _combinadic_rank(holes, self.pascal, self.rank_weight)

    def _remember(self, cache, key, value, size: int):
        with self._lock:
            if key in cache:
                return cache[key]
            # Include a conservative allowance for Python objects and dictionary entries.
            size += 256
            if size <= self.cache_limit - self.cache_bytes:
                cache[key] = value
                self.cache_bytes += size
        return value

    def get_byte(self, byte_idx: int) -> np.ndarray:
        arr = self._byte_cache.get(byte_idx)
        if arr is None:
            if self.basis.ndim == 1:
                if _IS_LITTLE_ENDIAN:
                    arr = np.ascontiguousarray(
                        self.basis.view(np.uint8).reshape(-1, 8)[:, byte_idx]
                    )
                else:
                    arr = ((self.basis >> np.uint64(byte_idx * 8)) & np.uint64(0xFF)).astype(
                        np.uint8
                    )
            else:
                n_words = self.basis.shape[1]
                if _IS_LITTLE_ENDIAN:
                    arr = np.ascontiguousarray(
                        self.basis.view(np.uint8).reshape(self.dim, n_words * 8)[:, byte_idx]
                    )
                else:
                    w = byte_idx >> 3
                    b = (byte_idx & 7) << 3
                    arr = ((self.basis[:, w] >> np.uint64(b)) & np.uint64(0xFF)).astype(np.uint8)
            arr.setflags(write=False)
            arr = self._remember(self._byte_cache, byte_idx, arr, arr.nbytes)
        return arr

    def get_idx1(self, q: int) -> np.ndarray:
        arr = self._idx1_cache.get(q)
        if arr is None:
            arr = np.flatnonzero(_bit_is_set(self.basis, self.n, q)).astype(
                self.idx_dtype, copy=False
            )
            arr.setflags(write=False)
            arr = self._remember(self._idx1_cache, q, arr, arr.nbytes)
        return arr

    def get_idx0(self, q: int) -> np.ndarray:
        arr = self._idx0_cache.get(q)
        if arr is None:
            arr = np.flatnonzero(~_bit_is_set(self.basis, self.n, q)).astype(
                self.idx_dtype, copy=False
            )
            arr.setflags(write=False)
            arr = self._remember(self._idx0_cache, q, arr, arr.nbytes)
        return arr

    def get_pair_hop(self, q0: int, q1: int) -> tuple[np.ndarray, np.ndarray]:
        """Return 1-to-1 paired (idx_01, idx_10) for qubits (q0, q1)."""
        if self.k == 0 or self.k == self.n:
            empty = np.empty(0, dtype=self.idx_dtype)
            return empty, empty
        swapped = q0 > q1
        a, b = (q1, q0) if swapped else (q0, q1)
        pair = self._pair_hop_cache.get((a, b))
        if pair is None:
            m_a = _bit_is_set(self.basis, self.n, a)
            m_b = _bit_is_set(self.basis, self.n, b)
            idx_01 = np.flatnonzero((~m_a) & m_b).astype(self.idx_dtype, copy=False)
            idx_10 = np.flatnonzero(m_a & (~m_b)).astype(self.idx_dtype, copy=False)
            idx_01.setflags(write=False)
            idx_10.setflags(write=False)
            pair = (idx_01, idx_10)
            pair = self._remember(self._pair_hop_cache, (a, b), pair, idx_01.nbytes + idx_10.nbytes)
        return (pair[1], pair[0]) if swapped else pair

    def get_pair_11(self, q0: int, q1: int) -> np.ndarray:
        if self.k < 2:
            return np.empty(0, dtype=self.idx_dtype)
        key = (q1, q0) if q0 > q1 else (q0, q1)
        arr = self._pair_11_cache.get(key)
        if arr is None:
            m_a = _bit_is_set(self.basis, self.n, key[0])
            m_b = _bit_is_set(self.basis, self.n, key[1])
            arr = np.flatnonzero(m_a & m_b).astype(self.idx_dtype, copy=False)
            arr.setflags(write=False)
            arr = self._remember(self._pair_11_cache, key, arr, arr.nbytes)
        return arr

    def get_pair_00(self, q0: int, q1: int) -> np.ndarray:
        if self.k > self.n - 2:
            return np.empty(0, dtype=self.idx_dtype)
        key = (q1, q0) if q0 > q1 else (q0, q1)
        arr = self._pair_00_cache.get(key)
        if arr is None:
            m_a = _bit_is_set(self.basis, self.n, key[0])
            m_b = _bit_is_set(self.basis, self.n, key[1])
            arr = np.flatnonzero((~m_a) & (~m_b)).astype(self.idx_dtype, copy=False)
            arr.setflags(write=False)
            arr = self._remember(self._pair_00_cache, key, arr, arr.nbytes)
        return arr

    def get_compiled_observable(self, observable) -> _CompiledObservable:
        with self._lock:
            cached = self._obs_cache.get(observable)
            if cached is not None:
                return cached
        compiled = _compile_observable(self, observable)
        nnz = 0 if compiled.all_src is None else int(compiled.all_src.size)
        if nnz <= _MAX_CACHED_OBS_NNZ:
            # Reserve storage for the lazy CSR representation as well.
            size = sum(
                arr.nbytes
                for arr in (compiled.diag_vec, compiled.all_src, compiled.all_dst, compiled.all_w)
                if arr is not None
            )
            if nnz >= _CSR_MIN_NNZ:
                size += nnz * 24 + (self.dim + 1) * 8
            with self._lock:
                if len(self._obs_cache) < _MAX_OBS_CACHE_PER_SECTOR:
                    return self._remember(self._obs_cache, observable, compiled, size)
        return compiled


_SECTOR_CACHE: OrderedDict[tuple[int, int, int], _SubspaceSector] = OrderedDict()
_SECTOR_CACHE_LOCK = threading.RLock()


def _get_sector(n: int, k: int, cache_limit: int = _MAX_SECTOR_AUX_BYTES) -> _SubspaceSector:
    key = (n, k, cache_limit)
    with _SECTOR_CACHE_LOCK:
        sector = _SECTOR_CACHE.get(key)
        if sector is not None:
            _SECTOR_CACHE.move_to_end(key)
            return sector
    sector = _SubspaceSector(n, k, cache_limit)
    if sector.resident_bytes + cache_limit > _MAX_SECTOR_CACHE_BYTES or not cache_limit:
        return sector
    with _SECTOR_CACHE_LOCK:
        existing = _SECTOR_CACHE.get(key)
        if existing is not None:
            _SECTOR_CACHE.move_to_end(key)
            return existing
        _SECTOR_CACHE[key] = sector
        while (
            len(_SECTOR_CACHE) > _MAX_SECTOR_CACHE_ENTRIES
            or sum(v.resident_bytes + v.cache_limit for v in _SECTOR_CACHE.values())
            > _MAX_SECTOR_CACHE_BYTES
        ):
            _SECTOR_CACHE.popitem(last=False)
    return sector


def _extract_pauli_masks(term, n: int) -> tuple[int, int, int]:
    """Return (flip_mask, z_mask, y_count) in big-endian bit order (q0 at bit n-1)."""
    flip_mask = 0
    z_mask = 0
    y_count = 0
    if isinstance(term, SparsePauliString):
        for q, p in term.sites:
            bit = 1 << (n - 1 - q)
            if p == "X":
                flip_mask |= bit
            elif p == "Z":
                z_mask |= bit
            elif p == "Y":
                flip_mask |= bit
                z_mask |= bit
                y_count += 1
    else:
        for q, p in enumerate(term.paulis):
            if p == "I":
                continue
            bit = 1 << (n - 1 - q)
            if p == "X":
                flip_mask |= bit
            elif p == "Z":
                z_mask |= bit
            else:
                flip_mask |= bit
                z_mask |= bit
                y_count += 1
    return flip_mask, z_mask, y_count


def _compile_observable(sector: _SubspaceSector, observable) -> _CompiledObservable:
    """Compile an observable into fused diagonal and grouped off-diagonal subspace actions."""
    n = sector.n
    k = sector.k
    basis = sector.basis
    idx_dtype = sector.idx_dtype

    const_offset = 0.0
    diag_terms: dict[int, float] = {}
    offdiag_groups: dict[int, list[tuple[int, int, float]]] = {}

    for term in _pauli_terms(observable):
        coeff = float(term.coefficient)
        if coeff == 0.0:
            continue
        flip_mask, z_mask, y_count = _extract_pauli_masks(term, n)
        if flip_mask == 0:
            if z_mask == 0:
                const_offset += coeff
            else:
                diag_terms[z_mask] = diag_terms.get(z_mask, 0.0) + coeff
        else:
            if k == 0 or k == n or (flip_mask.bit_count() & 1):
                continue
            offdiag_groups.setdefault(flip_mask, []).append((z_mask, y_count, coeff))

    diag_vec: np.ndarray | None = None
    if diag_terms:
        diag_vec = np.full(sector.dim, const_offset, dtype=np.float64)
        const_offset = 0.0
        for z_mask, coeff in diag_terms.items():
            if coeff == 0.0:
                continue
            bc = z_mask.bit_count()
            if bc == 1:
                q = n - 1 - (z_mask.bit_length() - 1)
                diag_vec += coeff
                diag_vec[sector.get_idx1(q)] -= 2.0 * coeff
            elif bc == 2:
                lsb = z_mask & -z_mask
                hi = z_mask ^ lsb
                q_hi = n - 1 - (hi.bit_length() - 1)
                q_lo = n - 1 - (lsb.bit_length() - 1)
                idx_01, idx_10 = sector.get_pair_hop(q_hi, q_lo)
                diag_vec += coeff
                if idx_01.size:
                    diag_vec[idx_01] -= 2.0 * coeff
                    diag_vec[idx_10] -= 2.0 * coeff
            else:
                neg = _parity_u64(basis, z_mask)
                diag_vec += coeff
                diag_vec[neg] -= 2.0 * coeff
        diag_vec.setflags(write=False)

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    for flip_mask, group in offdiag_groups.items():
        bc = flip_mask.bit_count()
        if bc == 2:
            lsb = flip_mask & -flip_mask
            hi = flip_mask ^ lsb
            q_hi = n - 1 - (hi.bit_length() - 1)
            q_lo = n - 1 - (lsb.bit_length() - 1)
            src_idx, dst_idx = sector.get_pair_hop(q_hi, q_lo)
            if src_idx.size == 0:
                continue
        else:
            # Restrict to x < (x ^ flip_mask) by requiring the MSB of flip_mask to be 0 in x.
            q_msb = n - 1 - (flip_mask.bit_length() - 1)
            cand_idx = sector.get_idx0(q_msb)
            if cand_idx.size == 0:
                continue
            cand_states = basis[cand_idx]
            if basis.ndim == 1:
                half_bc = np.uint64(bc >> 1)
                valid = _popcount_uint(cand_states & np.uint64(flip_mask)) == half_bc
                if not np.any(valid):
                    continue
                src_idx = cand_idx[valid]
                dst_states = basis[src_idx] ^ np.uint64(flip_mask)
            else:
                flip_words = _int_to_words(flip_mask, basis.shape[1])
                valid = _popcount_uint(cand_states & flip_words[None, :]).sum(axis=1) == (bc >> 1)
                if not np.any(valid):
                    continue
                src_idx = cand_idx[valid]
                dst_states = basis[src_idx] ^ flip_words[None, :]
            dst_idx = sector.rank(dst_states).astype(idx_dtype, copy=False)

        src_states = basis[src_idx]
        w = np.zeros(src_idx.size, dtype=np.complex128)
        for z_mask, y_count, coeff in group:
            phase_coeff = coeff * ((1j) ** y_count)
            if z_mask == 0:
                w += phase_coeff
            else:
                neg = _parity_u64(src_states, z_mask)
                w += phase_coeff
                w[neg] -= 2.0 * phase_coeff

        nz = (w.real != 0.0) | (w.imag != 0.0)
        if not np.any(nz):
            continue
        if not np.all(nz):
            src_idx = src_idx[nz]
            dst_idx = dst_idx[nz]
            w = w[nz]
        src_parts.append(src_idx)
        dst_parts.append(dst_idx)
        w_parts.append(w)

    if not src_parts:
        return _CompiledObservable(
            dim=sector.dim,
            const_offset=const_offset,
            diag_vec=diag_vec,
            all_src=None,
            all_dst=None,
            all_w=None,
            is_real=True,
        )

    all_src = src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
    all_dst = dst_parts[0] if len(dst_parts) == 1 else np.concatenate(dst_parts)
    all_w_c = w_parts[0] if len(w_parts) == 1 else np.concatenate(w_parts)
    is_real = not bool(np.any(all_w_c.imag))
    if is_real:
        all_w = np.ascontiguousarray(all_w_c.real, dtype=np.float64)
    else:
        all_w = np.ascontiguousarray(all_w_c, dtype=np.complex128)
    all_src.setflags(write=False)
    all_dst.setflags(write=False)
    all_w.setflags(write=False)
    return _CompiledObservable(
        dim=sector.dim,
        const_offset=const_offset,
        diag_vec=diag_vec,
        all_src=all_src,
        all_dst=all_dst,
        all_w=all_w,
        is_real=is_real,
    )


def _eval_compiled_observable(
    state: np.ndarray,
    compiled: _CompiledObservable,
    probs: np.ndarray | None,
    *,
    allow_csr: bool = True,
) -> tuple[float, np.ndarray | None]:
    total = 0.0
    if compiled.diag_vec is not None:
        if probs is None:
            probs = state.real * state.real + state.imag * state.imag
        total += float(np.dot(compiled.diag_vec, probs))
    elif compiled.const_offset != 0.0:
        if probs is None:
            probs = state.real * state.real + state.imag * state.imag
        total += compiled.const_offset * float(np.sum(probs))

    if compiled.all_src is not None:
        nnz = int(compiled.all_src.size)
        csr = compiled._csr
        if (
            csr is None
            and allow_csr
            and nnz >= _CSR_MIN_NNZ
            and (nnz <= _CSR_EAGER_MAX_NNZ or compiled._eval_count >= 1)
        ):
            from scipy.sparse import coo_matrix

            csr = coo_matrix(
                (compiled.all_w, (compiled.all_dst, compiled.all_src)),
                shape=(compiled.dim, compiled.dim),
            ).tocsr()
            compiled._csr = csr
        compiled._eval_count += 1

        if csr is not None:
            if compiled.is_real:
                sr = state.real
                si = state.imag
                total += 2.0 * float(np.dot(sr, csr.dot(sr)) + np.dot(si, csr.dot(si)))
            else:
                total += 2.0 * float(np.real(np.vdot(state, csr.dot(state))))
        else:
            a_src = state[compiled.all_src]
            a_dst = state[compiled.all_dst]
            if compiled.is_real:
                re_prod = a_dst.real * a_src.real + a_dst.imag * a_src.imag
                total += 2.0 * float(np.dot(compiled.all_w, re_prod))
            else:
                total += 2.0 * float(np.real(np.vdot(a_dst, a_src * compiled.all_w)))
    return total, probs


def _flush_pending_diagonal(
    state: np.ndarray,
    sector: _SubspaceSector,
    pending_1q: dict[int, complex],
    pending_byte_2q: dict[int, list[tuple[int, int, int, complex]]],
    cdtype: np.dtype,
    use_idx1: bool,
) -> complex:
    """Flush accumulated 1q and same-byte 2q diagonal gates using byte LUTs where profitable."""
    if not pending_1q and not pending_byte_2q:
        return 1.0 + 0.0j

    n = sector.n
    ctype = cdtype.type
    extra_global = 1.0 + 0.0j

    by_byte_1q: dict[int, list[tuple[int, int, complex]]] = {}
    for q, phase in pending_1q.items():
        if phase == 1.0:
            continue
        bit_pos = n - 1 - q
        by_byte_1q.setdefault(bit_pos >> 3, []).append((q, bit_pos & 7, phase))

    active_bytes = set(by_byte_1q.keys()) | set(pending_byte_2q.keys())
    for byte_idx in active_bytes:
        gates_1q = by_byte_1q.get(byte_idx, ())
        gates_2q = pending_byte_2q.get(byte_idx, ())
        total_gates = len(gates_1q) + len(gates_2q)
        if total_gates == 0:
            continue
        if total_gates == 1 and len(gates_1q) == 1:
            q, _, phase = gates_1q[0]
            if use_idx1 or phase == 0.0:
                idx = sector.get_idx1(q)
                if idx.size:
                    state[idx] *= ctype(phase)
            else:
                extra_global *= phase
                idx = sector.get_idx0(q)
                if idx.size:
                    state[idx] *= ctype(1.0 / phase)
            continue

        lut = np.ones(256, dtype=cdtype)
        for _, local_bit, phase in gates_1q:
            step = 1 << local_bit
            lut.reshape(-1, 2, step)[:, 1, :] *= ctype(phase)
        for kind, b0, b1, phase in gates_2q:
            if kind == 0:
                # cz / cp: multiply entries where both local bits b0 and b1 are 1
                mask = (1 << b0) | (1 << b1)
                lut[(_BYTE_VALS & mask) == mask] *= ctype(phase)
            else:
                # rzz: multiply entries where local bits b0 and b1 differ
                diff = (((_BYTE_VALS >> b0) ^ (_BYTE_VALS >> b1)) & 1) != 0
                lut[diff] *= ctype(phase)
        state *= lut[sector.get_byte(byte_idx)]

    pending_1q.clear()
    pending_byte_2q.clear()
    return extra_global


@dataclass(frozen=True)
class SubspaceSimConfig:
    """Configuration for symmetry-subspace and checkpointed statevector simulators."""

    max_qubits: int | None = None
    max_subspace_dim: int | None = None
    max_memory_mb: float | None = None
    tolerance: float = 1e-12
    dtype: str = "complex128"
    segments: int = 4

    def __post_init__(self) -> None:
        if self.max_qubits is not None:
            integer(self.max_qubits, "max_qubits", 1)
        if self.max_subspace_dim is not None:
            integer(self.max_subspace_dim, "max_subspace_dim", 1)
        if (
            not isinstance(self.tolerance, (int, float))
            or isinstance(self.tolerance, bool)
            or self.tolerance <= 0
        ):
            raise ValidationError("tolerance must be a positive finite number.")
        if not math.isfinite(self.tolerance):
            raise ValidationError("tolerance must be finite.")
        if self.dtype not in ("complex128", "complex64"):
            raise ValidationError("dtype must be 'complex128' or 'complex64'.")
        integer(self.segments, "segments", 1)


@dataclass(frozen=True)
class SubspaceSimReport:
    """Result report from SymmetrySubspaceSimulator.simulate."""

    num_qubits: int
    particle_number: int
    subspace_dim: int
    full_dim: int
    compression_ratio: float
    statevector_subspace: np.ndarray
    expectations: tuple[float, ...]
    elapsed_ms: float = 0.0


def _normalize_occupation(initial_occupation, num_qubits: int) -> tuple[int, ...]:
    if initial_occupation is None:
        return ()
    if isinstance(initial_occupation, str):
        if len(initial_occupation) != num_qubits or set(initial_occupation) - {"0", "1"}:
            raise ValidationError(
                f"Bitstring initial_occupation must have length {num_qubits} over '0' and '1'."
            )
        return tuple(q for q, ch in enumerate(initial_occupation) if ch == "1")
    if isinstance(initial_occupation, (bytes, Mapping)):
        raise ValidationError("initial_occupation must be a sequence of occupied qubit indices.")
    try:
        occ = tuple(integer(q, "occupied qubit") for q in initial_occupation)
    except TypeError as exc:
        raise ValidationError("initial_occupation must be an iterable of qubit indices.") from exc
    if any(q >= num_qubits for q in occ) or len(set(occ)) != len(occ):
        raise ValidationError(
            f"initial_occupation indices must be unique integers in [0, {num_qubits})."
        )
    return occ


def _normalize_observables(observables, num_qubits: int) -> tuple:
    if observables is None:
        return ()
    if isinstance(observables, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)):
        obs_tuple = (observables,)
    else:
        obs_tuple = _observables(observables, num_qubits, label="Subspace")
    for ob in obs_tuple:
        for term in _pauli_terms(ob):
            width = len(term.paulis) if isinstance(term, PauliString) else term.num_qubits
            if width != num_qubits:
                raise ValidationError("Observable width must match circuit.num_qubits.")
    return obs_tuple


def _normalize_scalar_bindings(
    circuit: Circuit, bindings: Mapping[str, object] | None
) -> dict[str, float]:
    required = set(circuit.parameters)
    if bindings is None:
        if required:
            raise ValidationError("Circuit has unbound parameters; bindings must be provided.")
        return {}
    if not isinstance(bindings, Mapping):
        raise ValidationError("bindings must be a mapping from parameter name to real scalar.")
    if set(bindings) != required:
        raise ValidationError("bindings must match circuit parameter names exactly.")
    resolved: dict[str, float] = {}
    for name, val in bindings.items():
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Binding for {name!r} must be a real scalar.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValidationError(f"Binding for {name!r} must be finite.")
        resolved[name] = fval
    return resolved


class SymmetrySubspaceSimulator:
    """U(1) particle-number (fixed Hamming weight k) subspace simulator."""

    def __init__(self, config: SubspaceSimConfig | None = None) -> None:
        if config is not None and not isinstance(config, SubspaceSimConfig):
            raise ValidationError("config must be a SubspaceSimConfig instance.")
        self.config = config or SubspaceSimConfig()

    def _validate_unitary_u1(self, matrix: np.ndarray, num_gate_qubits: int) -> None:
        tol = self.config.tolerance
        if num_gate_qubits == 1:
            if abs(matrix[0, 1]) > tol or abs(matrix[1, 0]) > tol:
                raise ValidationError(
                    "1-qubit unitary gate does not conserve U(1) particle number."
                )
        elif num_gate_qubits == 2:
            if np.any(np.abs(matrix[_U1_FORBIDDEN_2Q_R, _U1_FORBIDDEN_2Q_C]) > tol):
                raise ValidationError(
                    "2-qubit unitary gate does not conserve U(1) particle number."
                )
        else:
            weights = np.fromiter(
                (i.bit_count() for i in range(matrix.shape[0])),
                dtype=np.intp,
                count=matrix.shape[0],
            )
            for row, weight in enumerate(weights):
                if np.any(np.abs(matrix[row, weights != weight]) > tol):
                    raise ValidationError(
                        f"{num_gate_qubits}-qubit unitary gate does not conserve "
                        "U(1) particle number."
                    )

    @staticmethod
    def _apply_conserving_matrix(state, sector, matrix, qubits) -> None:
        """Apply each local particle-number block, keeping spectator bits fixed."""
        local_dim = matrix.shape[0]
        patterns = np.zeros(sector.dim, dtype=np.intp)
        for q in qubits:
            patterns <<= 1
            patterns |= _bit_is_set(sector.basis, sector.n, q)
        order = np.argsort(patterns, kind="stable")
        counts = np.bincount(patterns, minlength=local_dim)
        offsets = np.empty(local_dim + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        blocks: dict[int, list[int]] = {}
        for pattern in np.flatnonzero(counts):
            blocks.setdefault(int(pattern).bit_count(), []).append(int(pattern))
        for block in blocks.values():
            # Sorting by local bits preserves ascending spectator order within each pattern.
            indices = np.stack([order[offsets[p] : offsets[p + 1]] for p in block])
            state[indices] = matrix[np.ix_(block, block)] @ state[indices]

    def expand_statevector(self, report: SubspaceSimReport) -> np.ndarray:
        """Expand a subspace statevector into the full 2^n Hilbert space."""
        budget = check_qubit_memory_budget(
            report.num_qubits,
            exponent_scale=1,
            itemsize=report.statevector_subspace.dtype.itemsize,
            copies=1,
            max_memory_mb=self.config.max_memory_mb,
            label="Expanded dense statevector",
        )
        if report.num_qubits >= sys.maxsize.bit_length():
            raise ResourceError("Expanded dense statevector exceeds NumPy index capacity.")
        if (
            not 0 <= report.particle_number <= report.num_qubits
            or report.full_dim != 1 << report.num_qubits
            or report.subspace_dim != math.comb(report.num_qubits, report.particle_number)
            or report.statevector_subspace.shape != (report.subspace_dim,)
        ):
            raise ValidationError("Inconsistent subspace report dimensions.")
        basis_bytes = report.subspace_dim * 8
        _require_workspace(
            report.full_dim * report.statevector_subspace.dtype.itemsize
            + report.statevector_subspace.nbytes
            + 4 * basis_bytes,
            budget,
            "Expanded dense statevector",
        )
        basis = _build_subspace_basis(report.num_qubits, report.particle_number)
        full = np.zeros(report.full_dim, dtype=report.statevector_subspace.dtype)
        full[basis] = report.statevector_subspace
        return full

    def simulate(
        self,
        circuit: Circuit,
        initial_occupation: Iterable[int] | str | None = None,
        observables=None,
        bindings: Mapping[str, object] | None = None,
    ) -> SubspaceSimReport:
        """Simulate a U(1)-conserving circuit directly in the C(n, k) subspace."""
        t0 = time.perf_counter()
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "SymmetrySubspaceSimulator requires a unitary circuit without effects."
            )
        n = circuit.num_qubits
        if self.config.max_qubits is not None and n > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {n} qubits, exceeding max_qubits={self.config.max_qubits}."
            )

        occ = _normalize_occupation(initial_occupation, n)
        k = len(occ)
        subspace_dim = math.comb(n, k)
        if self.config.max_subspace_dim is not None and subspace_dim > self.config.max_subspace_dim:
            raise ValidationError(
                f"Subspace dimension C({n}, {k})={subspace_dim} exceeds "
                f"max_subspace_dim={self.config.max_subspace_dim}."
            )
        budget = resolve_memory_budget_bytes(self.config.max_memory_mb)
        cdtype = np.dtype(self.config.dtype)
        ctype = cdtype.type
        rtype = np.float32 if cdtype == np.complex64 else np.float64
        if subspace_dim > sys.maxsize:
            raise ResourceError("Subspace dimension exceeds NumPy index capacity.")
        basis_bytes, pascal_bytes = _sector_storage(n, k, subspace_dim)
        # Account for Pascal construction, ranking, gather/scatter and readout scratch.
        base_workspace = 4 * basis_bytes + pascal_bytes + subspace_dim * (6 * cdtype.itemsize + 64)
        _require_workspace(base_workspace, budget, "Symmetry subspace")
        full_dim = 1 << n
        obs_tuple = _normalize_observables(observables, n)
        resolved = _normalize_scalar_bindings(circuit, bindings)
        max_width = max(
            (len(op.qubits) for op in circuit.operations if op.name not in _FAST_SUBSPACE_GATES),
            default=0,
        )
        gate_workspace = 48 << (2 * max_width) if max_width else 0
        required = base_workspace + gate_workspace
        _require_workspace(required, budget, "Symmetry subspace")
        cache_limit = min(_MAX_SECTOR_AUX_BYTES, (budget - required) // 2)
        readout_workspace = budget - required - cache_limit
        sector = _get_sector(n, k, cache_limit)
        state = np.zeros(subspace_dim, dtype=cdtype)

        if k == 0 or k == n:
            init_rank = 0
        else:
            pascal = sector.pascal
            init_rank = 0
            if k == sector.rank_weight:
                positions = sorted(n - 1 - q for q in occ)
            else:
                occupied = set(occ)
                positions = (pos for pos in range(n) if n - 1 - pos not in occupied)
            for j, pos in enumerate(positions, start=1):
                init_rank += int(pascal[pos, j])
            if k != sector.rank_weight:
                init_rank = subspace_dim - 1 - init_rank
        state[init_rank] = 1.0

        use_idx1 = k <= (n >> 1)
        global_factor = 1.0 + 0.0j
        pending_1q: dict[int, complex] = {}
        pending_byte_2q: dict[int, list[tuple[int, int, int, complex]]] = {}

        for op in circuit.operations:
            name = op.name
            if name == "barrier" or name == "id" or name == "i":
                continue

            if name == "z":
                q = op.qubits[0]
                pending_1q[q] = -pending_1q.get(q, 1.0 + 0.0j)
            elif name == "s":
                q = op.qubits[0]
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * 1j
            elif name == "sdg":
                q = op.qubits[0]
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * (-1j)
            elif name == "t":
                q = op.qubits[0]
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * _T_PHASE
            elif name == "tdg":
                q = op.qubits[0]
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * _TDG_PHASE
            elif name == "p":
                theta = float(op.params[0].evaluate(resolved))
                q = op.qubits[0]
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * cmath.exp(1j * theta)
            elif name == "rz":
                theta = float(op.params[0].evaluate(resolved))
                q = op.qubits[0]
                global_factor *= cmath.exp(-0.5j * theta)
                pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * cmath.exp(1j * theta)
            elif name == "cz":
                q0, q1 = op.qubits
                b0_pos = n - 1 - q0
                b1_pos = n - 1 - q1
                if (b0_pos >> 3) == (b1_pos >> 3) and (pending_1q or pending_byte_2q):
                    pending_byte_2q.setdefault(b0_pos >> 3, []).append(
                        (0, b0_pos & 7, b1_pos & 7, -1.0 + 0.0j)
                    )
                else:
                    idx_11 = sector.get_pair_11(q0, q1)
                    if idx_11.size:
                        state[idx_11] *= rtype(-1.0)
            elif name == "cp":
                q0, q1 = op.qubits
                theta = float(op.params[0].evaluate(resolved))
                b0_pos = n - 1 - q0
                b1_pos = n - 1 - q1
                if (b0_pos >> 3) == (b1_pos >> 3) and (pending_1q or pending_byte_2q):
                    pending_byte_2q.setdefault(b0_pos >> 3, []).append(
                        (0, b0_pos & 7, b1_pos & 7, cmath.exp(1j * theta))
                    )
                else:
                    idx_11 = sector.get_pair_11(q0, q1)
                    if idx_11.size:
                        state[idx_11] *= ctype(cmath.exp(1j * theta))
            elif name == "rzz":
                q0, q1 = op.qubits
                theta = float(op.params[0].evaluate(resolved))
                global_factor *= cmath.exp(-0.5j * theta)
                b0_pos = n - 1 - q0
                b1_pos = n - 1 - q1
                if (b0_pos >> 3) == (b1_pos >> 3) and (pending_1q or pending_byte_2q):
                    pending_byte_2q.setdefault(b0_pos >> 3, []).append(
                        (1, b0_pos & 7, b1_pos & 7, cmath.exp(1j * theta))
                    )
                else:
                    idx_01, idx_10 = sector.get_pair_hop(q0, q1)
                    if idx_01.size:
                        ratio = ctype(cmath.exp(1j * theta))
                        state[idx_01] *= ratio
                        state[idx_10] *= ratio
            elif name == "swap":
                if pending_1q or pending_byte_2q:
                    global_factor *= _flush_pending_diagonal(
                        state, sector, pending_1q, pending_byte_2q, cdtype, use_idx1
                    )
                q0, q1 = op.qubits
                idx_01, idx_10 = sector.get_pair_hop(q0, q1)
                if idx_01.size:
                    a01 = state[idx_01]
                    state[idx_01] = state[idx_10]
                    state[idx_10] = a01
            elif name == "iswap":
                if pending_1q or pending_byte_2q:
                    global_factor *= _flush_pending_diagonal(
                        state, sector, pending_1q, pending_byte_2q, cdtype, use_idx1
                    )
                q0, q1 = op.qubits
                idx_01, idx_10 = sector.get_pair_hop(q0, q1)
                if idx_01.size:
                    a01 = state[idx_01]
                    ij = ctype(1j)
                    state[idx_01] = ij * state[idx_10]
                    state[idx_10] = ij * a01
            else:
                nq = len(op.qubits)
                mat = _numpy_gate_matrix(name, [p.evaluate(resolved) for p in op.params], op.matrix)
                self._validate_unitary_u1(mat, nq)
                mat = mat.astype(cdtype, copy=False)
                if nq == 1:
                    q = op.qubits[0]
                    d0 = complex(mat[0, 0])
                    d1 = complex(mat[1, 1])
                    if d0 != 0.0:
                        global_factor *= d0
                        pending_1q[q] = pending_1q.get(q, 1.0 + 0.0j) * (d1 / d0)
                    else:
                        if pending_1q or pending_byte_2q:
                            global_factor *= _flush_pending_diagonal(
                                state, sector, pending_1q, pending_byte_2q, cdtype, use_idx1
                            )
                        idx0 = sector.get_idx0(q)
                        if idx0.size:
                            state[idx0] = 0.0
                        if d1 != 1.0:
                            idx1 = sector.get_idx1(q)
                            if idx1.size:
                                state[idx1] *= ctype(d1)
                else:
                    if pending_1q or pending_byte_2q:
                        global_factor *= _flush_pending_diagonal(
                            state, sector, pending_1q, pending_byte_2q, cdtype, use_idx1
                        )
                    if nq > 2:
                        self._apply_conserving_matrix(state, sector, mat, op.qubits)
                        continue
                    q0, q1 = op.qubits
                    u00 = mat[0, 0]
                    u11 = mat[3, 3]
                    if u00 != 1.0:
                        idx_00 = sector.get_pair_00(q0, q1)
                        if idx_00.size:
                            state[idx_00] *= u00
                    if u11 != 1.0:
                        idx_11 = sector.get_pair_11(q0, q1)
                        if idx_11.size:
                            state[idx_11] *= u11
                    idx_01, idx_10 = sector.get_pair_hop(q0, q1)
                    if idx_01.size:
                        u01_01 = mat[1, 1]
                        u01_10 = mat[1, 2]
                        u10_01 = mat[2, 1]
                        u10_10 = mat[2, 2]
                        if not (
                            u01_01 == 1.0 and u10_10 == 1.0 and u01_10 == 0.0 and u10_01 == 0.0
                        ):
                            a01 = state[idx_01]
                            a10 = state[idx_10]
                            out01 = a01 * u01_01
                            out01 += a10 * u01_10
                            a10 *= u10_10
                            a10 += a01 * u10_01
                            state[idx_01] = out01
                            state[idx_10] = a10

        if pending_1q or pending_byte_2q:
            global_factor *= _flush_pending_diagonal(
                state, sector, pending_1q, pending_byte_2q, cdtype, use_idx1
            )

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            global_factor *= cmath.exp(1j * gp)
        if global_factor != 1.0:
            state *= ctype(global_factor)

        if obs_tuple:
            probs: np.ndarray | None = None
            exp_list: list[float] = []
            for ob in obs_tuple:
                terms = _pauli_terms(ob)
                if subspace_dim * 96 * len(terms) <= readout_workspace:
                    compiled = sector.get_compiled_observable(ob)
                    val, probs = _eval_compiled_observable(state, compiled, probs)
                    del compiled
                else:
                    # Keep peak readout scratch independent of Hamiltonian term count.
                    val = 0.0
                    for term in terms:
                        compiled = _compile_observable(sector, term)
                        contribution, probs = _eval_compiled_observable(
                            state, compiled, probs, allow_csr=False
                        )
                        val += contribution
                        del compiled
                exp_list.append(val)
            expectations = tuple(exp_list)
        else:
            expectations = ()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            compression_ratio = full_dim / subspace_dim
        except OverflowError:
            compression_ratio = math.inf
        return SubspaceSimReport(
            num_qubits=n,
            particle_number=k,
            subspace_dim=subspace_dim,
            full_dim=full_dim,
            compression_ratio=compression_ratio,
            statevector_subspace=state,
            expectations=expectations,
            elapsed_ms=elapsed_ms,
        )


class CheckpointStatevectorSimulator:
    """Low-memory statevector simulator with segmented gradient checkpointing for adjoint VJP."""

    def __init__(self, config: SubspaceSimConfig | None = None) -> None:
        if config is not None and not isinstance(config, SubspaceSimConfig):
            raise ValidationError("config must be a SubspaceSimConfig instance.")
        self.config = config or SubspaceSimConfig()
        self.last_num_checkpoints: int = 0
        self.last_peak_states: int = 0

    def statevector(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute full statevector for a unitary circuit."""
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "CheckpointStatevectorSimulator requires a unitary circuit without effects."
            )
        itemsize = np.dtype(self.config.dtype).itemsize
        budget = check_qubit_memory_budget(
            circuit.num_qubits,
            exponent_scale=1,
            itemsize=itemsize,
            copies=4,
            max_memory_mb=self.config.max_memory_mb,
            max_qubits=self.config.max_qubits,
            label="Checkpointed statevector",
        )
        local_width = max(
            (len(op.qubits) for op in circuit.operations if op.name != "barrier"), default=0
        )
        _require_workspace(
            (4 * itemsize << circuit.num_qubits) + (32 << (2 * local_width)),
            budget,
            "Checkpointed statevector",
        )
        resolved = _normalize_scalar_bindings(circuit, bindings)
        ops = _TensorOps()
        cdtype = np.dtype(self.config.dtype)
        state = np.zeros((1 << circuit.num_qubits,), dtype=cdtype)
        state[0] = 1.0
        for op in circuit.operations:
            if op.name == "barrier":
                continue
            matrix = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(state.dtype, copy=False)
            state = _apply_matrix(state, matrix, op.qubits, circuit.num_qubits, ops)
        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            state *= cdtype.type(cmath.exp(1j * gp))
        return state

    def adjoint_vjp_checkpointed(
        self,
        circuit: Circuit,
        observable,
        bindings,
        segments: int | None = _UNSET,  # type: ignore[assignment]
        *,
        cotangents=None,
        parameters=None,
    ) -> np.ndarray:
        """Compute exact adjoint VJP using segmented gradient checkpointing.

        Caches only O(sqrt(G)) or `segments` checkpoint statevectors during the
        forward sweep, recomputing each segment's local forward states during the
        reverse sweep.
        """
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "Adjoint differentiation requires a unitary circuit without effects."
            )
        cdtype = np.dtype(self.config.dtype)
        budget = check_qubit_memory_budget(
            circuit.num_qubits,
            exponent_scale=1,
            itemsize=cdtype.itemsize,
            copies=2,
            max_memory_mb=self.config.max_memory_mb,
            max_qubits=self.config.max_qubits,
            label="Checkpointed adjoint",
        )

        if isinstance(observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)):
            obs_input = (observable,)
        else:
            obs_input = observable
        obs_tuple = _observables(obs_input, circuit.num_qubits, label="CheckpointedAdjoint")

        symbols = circuit.parameters
        names = _names(parameters, symbols)
        positions = {name: i for i, name in enumerate(names)}

        resolved_bindings, count = _binding_columns(
            bindings, symbols, None, label="CheckpointedAdjoint"
        )
        # Budget the binding snapshot, cotangents and returned gradient before allocation.
        fixed_bytes = count * 8 * (len(symbols) + len(obs_tuple) + len(names))
        _require_workspace(fixed_bytes, budget, "Checkpointed adjoint batch metadata")
        if cotangents is None:
            cotangent_arr = np.ones((count, len(obs_tuple)), dtype=float)
        else:
            cotangent_arr = _real_array(cotangents, (count, len(obs_tuple)), "Cotangents")

        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        num_ops = len(ops_list)
        if segments is _UNSET:
            seg_count = min(self.config.segments, max(1, num_ops))
        elif segments is None:
            seg_count = max(1, math.isqrt(num_ops)) if num_ops > 0 else 1
        else:
            integer(segments, "segments", 1)
            seg_count = min(segments, max(1, num_ops))

        op_derivs = [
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
            for op in ops_list
        ]

        if count == 0 or not any(op_derivs):
            circuit.global_phase.evaluate(resolved_bindings)
            for op in circuit.operations:
                for angle in op.params:
                    angle.evaluate(resolved_bindings)
            self.last_num_checkpoints = 0
            self.last_peak_states = 0
            return np.zeros((count, len(names)), dtype=float)

        # Partition operations into seg_count balanced segments.
        seg_ranges: list[tuple[int, int]] = []
        if num_ops > 0:
            base, extra = divmod(num_ops, seg_count)
            cursor = 0
            for s in range(seg_count):
                length = base + (1 if s < extra else 0)
                if length > 0:
                    seg_ranges.append((cursor, cursor + length))
                    cursor += length

        max_seg_len = max(end - start for start, end in seg_ranges)
        self.last_num_checkpoints = len(seg_ranges)
        self.last_peak_states = len(seg_ranges) + max_seg_len + 1
        # Include checkpoint/local state copies, readout and matrix cotangent
        # scratch, and the largest segment's retained batched local matrices.
        state_bytes = cdtype.itemsize << circuit.num_qubits
        matrix_bytes = [32 << (2 * len(op.qubits)) for op in ops_list]
        max_segment_bytes = max(sum(matrix_bytes[start:end]) for start, end in seg_ranges)
        term_count = sum(len(_pauli_terms(ob)) for ob in obs_tuple)
        row_bytes = (
            (self.last_peak_states + 8) * max(state_bytes, 16 << circuit.num_qubits)
            + max_segment_bytes
            + 4 * max(matrix_bytes)
            + 32 * (term_count + max_seg_len * 3 + len(names))
        )
        _require_workspace(fixed_bytes + row_bytes, budget, "Checkpointed adjoint")
        chunk_size = min(count, (budget - fixed_bytes) // row_bytes)
        result = np.zeros((count, len(names)), dtype=float)
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            columns = {name: values[start:end] for name, values in resolved_bindings.items()}
            circuit.global_phase.evaluate(columns)
            for op in ops_list:
                for angle in op.params:
                    angle.evaluate(columns)
            self._adjoint_chunk(
                circuit,
                obs_tuple,
                columns,
                cotangent_arr[start:end],
                result[start:end],
                ops_list,
                op_derivs,
                seg_ranges,
                cdtype,
            )

        if not np.isfinite(result).all():
            raise ValidationError("Checkpointed adjoint derivatives exceed finite real precision.")
        return result

    @staticmethod
    def _adjoint_chunk(
        circuit,
        obs_tuple,
        resolved_bindings,
        cotangent_arr,
        result,
        ops_list,
        op_derivs,
        seg_ranges,
        cdtype,
    ) -> None:
        ops = _TensorOps()
        count = result.shape[0]
        state = np.zeros((count, 1 << circuit.num_qubits), dtype=cdtype)
        state[:, 0] = 1.0

        # Forward pass: retain only segment-boundary checkpoint states.
        checkpoints: list[np.ndarray] = []
        for start, end in seg_ranges:
            checkpoints.append(state.copy())
            for k in range(start, end):
                op = ops_list[k]
                matrix = _gate_matrix(
                    op.name, [p.evaluate(resolved_bindings) for p in op.params], ops, op.matrix
                ).astype(state.dtype, copy=False)
                state = _apply_matrix(state, matrix, op.qubits, circuit.num_qubits, ops)

        costate = _costate(state, obs_tuple, cotangent_arr).astype(cdtype, copy=False)
        del state

        # Reverse pass: recompute one segment at a time from its checkpoint.
        for start, end in reversed(seg_ranges):
            seg_state = checkpoints.pop()
            local_states: list[np.ndarray] = [seg_state]
            local_matrices: list[np.ndarray] = []
            local_params: list[list[np.ndarray]] = []
            for k in range(start, end):
                op = ops_list[k]
                params = [p.evaluate(resolved_bindings) for p in op.params]
                matrix = _gate_matrix(op.name, params, ops, op.matrix).astype(
                    seg_state.dtype, copy=False
                )
                local_params.append(params)
                local_matrices.append(matrix)
                if k + 1 < end:
                    seg_state = _apply_matrix(seg_state, matrix, op.qubits, circuit.num_qubits, ops)
                    local_states.append(seg_state)

            for k in range(end - 1, start - 1, -1):
                op = ops_list[k]
                angles = op_derivs[k]
                matrix = local_matrices[k - start]
                before = local_states[k - start]
                if angles:
                    params = local_params[k - start]
                    local_grad = matrix_cotangent(
                        before, costate, op.qubits, circuit.num_qubits, ops
                    ).conj()
                    for index, coefficients in angles:
                        derivative = _derivative_matrix(op.name, params, index, matrix)
                        local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                        for position, coefficient in coefficients:
                            result[:, position] += local * coefficient.evaluate(resolved_bindings)
                inverse = matrix.conj().swapaxes(-1, -2)
                costate = _apply_matrix(costate, inverse, op.qubits, circuit.num_qubits, ops)

            del local_states, local_matrices, local_params
