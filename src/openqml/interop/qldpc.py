"""Quantum LDPC (qLDPC), Bivariate Bicycle Codes, and BP+OSD decoding.

CSS quantum error-correcting codes, IBM-style
Bivariate Bicycle (BB) codes over the group algebra F_2[x, y]/(x^l - 1, y^m - 1),
Belief Propagation with Ordered Statistics Decoding (BP+OSD-0 / OSD-CS),
and syndrome extraction circuit compilation to OpenQML native IR.
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import BackendError, NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, Operation
from ..sim import _rust

__all__ = [
    "CSSCode",
    "BivariateBicycleCode",
    "BPOSDResult",
    "BPOSDDecoder",
    "compile_qldpc_syndrome_circuit",
]

_MONOMIAL_FACTOR_RE = re.compile(r"^(?:(1)|([xy])(?:\^(-?\d+))?)$")
_BIT_MASKS_U64 = np.uint64(1) << np.arange(64, dtype=np.uint64)
_U64_ONE = np.uint64(1)
_U64_32 = np.uint64(32)
_U64_16 = np.uint64(16)
_U64_8 = np.uint64(8)
_U64_4 = np.uint64(4)
_U64_2 = np.uint64(2)


# Exact GF(2) linear algebra primitives (bit-packed pure NumPy)


def _validate_binary_matrix(
    matrix: object, name: str, *, allow_empty_rows: bool = False
) -> np.ndarray:
    """Validate and convert an array-like object to a 2D binary uint8 array."""
    try:
        arr = np.asarray(matrix)
    except Exception as exc:
        raise ValidationError(f"{name} must be a 2D binary matrix.") from exc
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be a 2D matrix; got ndim={arr.ndim}.")
    if (arr.shape[0] == 0 and not allow_empty_rows) or arr.shape[1] == 0:
        raise ValidationError(f"{name} must be non-empty; got shape={arr.shape}.")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8, copy=True)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValidationError(
            f"{name} must contain binary integers (0 or 1); got dtype={arr.dtype}."
        )
    if np.any((arr != 0) & (arr != 1)):
        raise ValidationError(f"{name} must contain only binary entries 0 and 1.")
    return arr.astype(np.uint8, copy=True)


def _validate_binary_vector(vector: object, length: int, name: str) -> np.ndarray:
    """Validate and convert an array-like object to a 1D binary uint8 vector."""
    try:
        arr = np.asarray(vector)
    except Exception as exc:
        raise ValidationError(f"{name} must be a 1D binary vector.") from exc
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be a 1D vector; got ndim={arr.ndim}.")
    if arr.shape[0] != length:
        raise ValidationError(f"{name} must have length {length}; got {arr.shape[0]}.")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8, copy=True)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValidationError(
            f"{name} must contain binary integers (0 or 1); got dtype={arr.dtype}."
        )
    if np.any((arr != 0) & (arr != 1)):
        raise ValidationError(f"{name} must contain only binary entries 0 and 1.")
    return arr.astype(np.uint8, copy=True)


def _validate_binary_batch(batch: object, length: int, name: str) -> np.ndarray:
    """Validate and convert an array-like object to a 2D binary uint8 batch ``(B, length)``."""
    try:
        arr = np.asarray(batch)
    except Exception as exc:
        raise ValidationError(f"{name} must be a 2D binary array.") from exc
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be a 2D array; got ndim={arr.ndim}.")
    if arr.shape[1] != length:
        raise ValidationError(f"{name} must have {length} columns; got shape={arr.shape}.")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8, copy=True)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValidationError(
            f"{name} must contain binary integers (0 or 1); got dtype={arr.dtype}."
        )
    if arr.size > 0 and np.any((arr != 0) & (arr != 1)):
        raise ValidationError(f"{name} must contain only binary entries 0 and 1.")
    return arr.astype(np.uint8, copy=True)


def _validate_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {ival}.")
    return ival


def _pack_rows_u64(matrix: np.ndarray) -> np.ndarray:
    """Pack a 2D binary matrix ``(rows, cols)`` into ``(rows, ceil(cols / 64))`` uint64 words."""
    rows, cols = matrix.shape
    if cols == 0:
        return np.zeros((rows, 0), dtype=np.uint64)
    n_words = (cols + 63) // 64
    packed_bytes = np.packbits(matrix, axis=1, bitorder="little")
    pad = n_words * 8 - packed_bytes.shape[1]
    if pad:
        packed_bytes = np.pad(packed_bytes, ((0, 0), (0, pad)), mode="constant")
    return np.ascontiguousarray(packed_bytes).view(np.uint64)


def _unpack_rows_u64(packed: np.ndarray, cols: int) -> np.ndarray:
    """Unpack a ``(rows, n_words)`` uint64 bit-packed matrix back to ``(rows, cols)`` uint8."""
    if cols == 0:
        return np.zeros((packed.shape[0], 0), dtype=np.uint8)
    return np.unpackbits(
        np.ascontiguousarray(packed).view(np.uint8), axis=1, count=cols, bitorder="little"
    )


def _parity_u64(x: np.ndarray) -> np.ndarray:
    """Compute bit-parity (popcount mod 2) of each uint64 element via SWAR reduction."""
    x = x ^ (x >> _U64_32)
    x ^= x >> _U64_16
    x ^= x >> _U64_8
    x ^= x >> _U64_4
    x ^= x >> _U64_2
    x ^= x >> _U64_ONE
    return (x & _U64_ONE).astype(np.uint8)


def _build_sparse_check_index(
    h_matrix: np.ndarray,
) -> tuple[bool, tuple[tuple[np.ndarray, np.ndarray], ...]]:
    """Group CSR check incidences by their true degree, or use packed GF(2).

    Compare the bytes gathered for a single parity row with a packed word
    sweep, rather than restricting the maximum check degree.
    """
    m, n = h_matrix.shape
    edges = int(np.count_nonzero(h_matrix))
    if not edges:
        return True, ()
    packed_bytes = m * ((n + 63) // 64) * np.dtype(np.uint64).itemsize
    if edges + m >= packed_bytes:
        return False, ()
    checks, cols = np.nonzero(h_matrix)
    offsets = np.empty(m + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(np.bincount(checks, minlength=m), out=offsets[1:])
    return True, _degree_groups(offsets, cols)


def _gf2_rref_impl(
    matrix: np.ndarray,
    *,
    max_pivot_col: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Bit-packed Reduced Row Echelon Form (RREF) over GF(2)."""
    mat = np.asarray(matrix, dtype=np.uint8)
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.uint8), []
    if mat.max() > 1:
        mat = mat & np.uint8(1)

    col_limit = cols if max_pivot_col is None else min(cols, max_pivot_col)

    # For small-to-medium matrices, bit-packed Python ints avoid per-column NumPy
    # dispatch overhead while operating on full rows in C-level integer XORs.
    if rows <= 220 and cols <= 384:
        pb = np.packbits(mat, axis=1, bitorder="little")
        nbytes = pb.shape[1]
        raw = pb.tobytes()
        row_ints = [
            int.from_bytes(raw[i * nbytes : (i + 1) * nbytes], "little") for i in range(rows)
        ]
        pivots: list[int] = []
        row = 0
        for col in range(col_limit):
            if row >= rows:
                break
            bit = 1 << col
            pivot_row = -1
            for r in range(row, rows):
                if row_ints[r] & bit:
                    pivot_row = r
                    break
            if pivot_row == -1:
                continue
            if pivot_row != row:
                row_ints[row], row_ints[pivot_row] = row_ints[pivot_row], row_ints[row]
            piv = row_ints[row]
            for r in range(rows):
                if r != row and (row_ints[r] & bit):
                    row_ints[r] ^= piv
            pivots.append(col)
            row += 1
        out_bytes = b"".join(x.to_bytes(nbytes, "little") for x in row_ints)
        out_pb = np.frombuffer(out_bytes, dtype=np.uint8).reshape(rows, nbytes)
        return np.unpackbits(out_pb, axis=1, count=cols, bitorder="little"), pivots

    # For larger matrices, use uint64 bit-packed vectorized row-XOR elimination.
    packed = _pack_rows_u64(mat)
    pivots = []
    row = 0
    for col in range(col_limit):
        if row >= rows:
            break
        w = col >> 6
        bit = _BIT_MASKS_U64[col & 63]
        nz_rel = np.flatnonzero(packed[row:, w] & bit)
        if nz_rel.size == 0:
            continue
        pivot_row = row + int(nz_rel[0])
        if pivot_row != row:
            tmp = packed[row].copy()
            packed[row] = packed[pivot_row]
            packed[pivot_row] = tmp
        piv_vec = packed[row].copy()
        nz = np.flatnonzero(packed[:, w] & bit)
        if nz.size > 1:
            packed[nz] ^= piv_vec
            packed[row] = piv_vec
        pivots.append(col)
        row += 1
    return _unpack_rows_u64(packed, cols), pivots


def _gf2_rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute the Reduced Row Echelon Form (RREF) of a binary matrix over GF(2)."""
    return _gf2_rref_impl(matrix)


def _gf2_rank(matrix: np.ndarray) -> int:
    """Compute exact rank over GF(2)."""
    mat = np.asarray(matrix, dtype=np.uint8)
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return 0
    if mat.max() > 1:
        mat = mat & np.uint8(1)

    if rows <= 384 and cols <= 512:
        pb = np.packbits(mat, axis=1, bitorder="little")
        nbytes = pb.shape[1]
        raw = pb.tobytes()
        basis: dict[int, int] = {}
        for i in range(rows):
            v = int.from_bytes(raw[i * nbytes : (i + 1) * nbytes], "little")
            while v:
                lsb = v & -v
                b = basis.get(lsb)
                if b is None:
                    basis[lsb] = v
                    break
                v ^= b
        return len(basis)

    packed = _pack_rows_u64(mat)
    rank = 0
    for col in range(cols):
        if rank >= rows:
            break
        w = col >> 6
        bit = _BIT_MASKS_U64[col & 63]
        sub = packed[rank:, w:]
        nz_rel = np.flatnonzero(sub[:, 0] & bit)
        if nz_rel.size == 0:
            continue
        p = int(nz_rel[0])
        if p != 0:
            tmp = sub[0].copy()
            sub[0] = sub[p]
            sub[p] = tmp
            nz_below = np.flatnonzero(sub[1:, 0] & bit)
            if nz_below.size:
                sub[1 + nz_below] ^= sub[0]
        elif nz_rel.size > 1:
            sub[nz_rel[1:]] ^= sub[0]
        rank += 1
    return rank


def _gf2_nullspace(matrix: np.ndarray) -> np.ndarray:
    """Return a basis for the right nullspace {v : M v = 0 mod 2} as row vectors."""
    rref, pivots = _gf2_rref(matrix)
    n_cols = matrix.shape[1]
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis = np.zeros((len(free_cols), n_cols), dtype=np.uint8)
    if free_cols:
        free_idx = np.asarray(free_cols, dtype=np.intp)
        basis[np.arange(len(free_cols)), free_idx] = 1
        if pivots:
            pivot_idx = np.asarray(pivots, dtype=np.intp)
            basis[:, pivot_idx] = rref[: len(pivots), free_idx].T
    return basis


def _gf2_invert(matrix: np.ndarray) -> np.ndarray:
    """Invert a square full-rank binary matrix over GF(2)."""
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValidationError(f"Expected square matrix for GF(2) inversion; got {matrix.shape}.")
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    aug = np.hstack([np.asarray(matrix, dtype=np.uint8) & np.uint8(1), np.eye(n, dtype=np.uint8)])
    rref, pivots = _gf2_rref_impl(aug, max_pivot_col=n)
    if len(pivots) < n or pivots[n - 1] >= n:
        raise ValidationError("Matrix is singular over GF(2) and cannot be inverted.")
    return rref[:, n:].copy()


def _gf2_matmul_packed(a_u64: np.ndarray, b_t_u64: np.ndarray) -> np.ndarray:
    """Compute ``A @ B (mod 2)`` from bit-packed uint64 rows of ``A`` and ``B.T``."""
    m = a_u64.shape[0]
    n = b_t_u64.shape[0]
    n_words = a_u64.shape[1]
    if m == 0 or n == 0 or n_words == 0:
        return np.zeros((m, n), dtype=np.uint8)

    block = 64
    if m <= block:
        if n_words == 1:
            x = a_u64[:, 0:1] & b_t_u64[None, :, 0]
        else:
            x = np.bitwise_xor.reduce(a_u64[:, None, :] & b_t_u64[None, :, :], axis=2)
        return _parity_u64(x)

    out = np.empty((m, n), dtype=np.uint8)
    for start in range(0, m, block):
        end = min(start + block, m)
        a_blk = a_u64[start:end]
        if n_words == 1:
            x = a_blk[:, 0:1] & b_t_u64[None, :, 0]
        else:
            x = np.bitwise_xor.reduce(a_blk[:, None, :] & b_t_u64[None, :, :], axis=2)
        out[start:end] = _parity_u64(x)
    return out


def _gf2_matvec_packed(a_u64: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute ``A @ v (mod 2)`` from bit-packed uint64 rows of ``A`` and binary 1D ``v``."""
    m, n_words = a_u64.shape
    if m == 0 or n_words == 0:
        return np.zeros(m, dtype=np.uint8)
    v_u64 = _pack_rows_u64(v.reshape(1, -1))[0]
    if n_words == 1:
        x = a_u64[:, 0] & v_u64[0]
    else:
        x = np.bitwise_xor.reduce(a_u64 & v_u64, axis=1)
    return _parity_u64(x)


def _gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact binary matrix multiplication over GF(2) using uint64 bit-packing."""
    a_arr = np.asarray(a, dtype=np.uint8)
    b_arr = np.asarray(b, dtype=np.uint8)
    if a_arr.size == 0 or b_arr.size == 0:
        if b_arr.ndim == 1:
            return np.zeros(a_arr.shape[0], dtype=np.uint8)
        return np.zeros((a_arr.shape[0], b_arr.shape[1]), dtype=np.uint8)
    if a_arr.max() > 1:
        a_arr = a_arr & np.uint8(1)
    if b_arr.max() > 1:
        b_arr = b_arr & np.uint8(1)

    a_u64 = _pack_rows_u64(a_arr)
    if b_arr.ndim == 1:
        return _gf2_matvec_packed(a_u64, b_arr)
    bt_u64 = _pack_rows_u64(np.ascontiguousarray(b_arr.T))
    return _gf2_matmul_packed(a_u64, bt_u64)


def _gf2_quotient_basis(ker_basis: np.ndarray, sub_matrix: np.ndarray) -> np.ndarray:
    """Construct a basis of span(ker_basis) / rowspace(sub_matrix) over GF(2)."""
    n_cols = sub_matrix.shape[1]
    if ker_basis.shape[0] == 0:
        return np.zeros((0, n_cols), dtype=np.uint8)

    sub_pb = np.packbits(
        np.asarray(sub_matrix, dtype=np.uint8) & np.uint8(1), axis=1, bitorder="little"
    )
    ker_pb = np.packbits(
        np.asarray(ker_basis, dtype=np.uint8) & np.uint8(1), axis=1, bitorder="little"
    )
    nbytes = sub_pb.shape[1]

    basis: dict[int, int] = {}
    sub_raw = sub_pb.tobytes()
    for i in range(sub_matrix.shape[0]):
        v = int.from_bytes(sub_raw[i * nbytes : (i + 1) * nbytes], "little")
        while v:
            lsb = v & -v
            b = basis.get(lsb)
            if b is None:
                basis[lsb] = v
                break
            v ^= b

    selected_idx: list[int] = []
    ker_raw = ker_pb.tobytes()
    for i in range(ker_basis.shape[0]):
        v = int.from_bytes(ker_raw[i * nbytes : (i + 1) * nbytes], "little")
        while v:
            lsb = v & -v
            b = basis.get(lsb)
            if b is None:
                basis[lsb] = v
                selected_idx.append(i)
                break
            v ^= b

    if not selected_idx:
        return np.zeros((0, n_cols), dtype=np.uint8)
    return np.ascontiguousarray(ker_basis[selected_idx], dtype=np.uint8)


# CSSCode & BivariateBicycleCode


class CSSCode:
    """Calderbank-Shor-Steane (CSS) quantum error-correcting code.

    Defined by two binary parity-check matrices ``hx`` (X-stabilizers) and
    ``hz`` (Z-stabilizers) satisfying the CSS orthogonality condition
    ``hx @ hz.T == 0 (mod 2)``.
    """

    def __init__(
        self,
        hx: Sequence[Sequence[int]] | np.ndarray,
        hz: Sequence[Sequence[int]] | np.ndarray,
        *,
        distance: int | None = None,
        name: str | None = None,
    ) -> None:
        hx_arr = _validate_binary_matrix(hx, "hx")
        hz_arr = _validate_binary_matrix(hz, "hz")
        if hx_arr.shape[1] != hz_arr.shape[1]:
            raise ValidationError(
                f"hx and hz must have the same number of columns (physical qubits); "
                f"got {hx_arr.shape[1]} and {hz_arr.shape[1]}."
            )
        hx_u64 = _pack_rows_u64(hx_arr)
        hz_u64 = _pack_rows_u64(hz_arr)
        if np.any(_gf2_matmul_packed(hx_u64, hz_u64)):
            raise ValidationError("CSS orthogonality condition failed: hx @ hz.T != 0 (mod 2).")
        if distance is not None:
            distance = _validate_positive_int(distance, "distance", minimum=1)
        if name is not None and not isinstance(name, str):
            raise ValidationError(f"name must be a string or None; got {type(name).__name__}.")

        self._hx: np.ndarray = hx_arr
        self._hz: np.ndarray = hz_arr
        self._hx_u64: np.ndarray = hx_u64
        self._hz_u64: np.ndarray = hz_u64
        self._hx_sparse: tuple[bool, tuple[tuple[np.ndarray, np.ndarray], ...]] | None = None
        self._hz_sparse: tuple[bool, tuple[tuple[np.ndarray, np.ndarray], ...]] | None = None
        self._n: int = int(hx_arr.shape[1])
        self._rank_x: int = _gf2_rank(hx_arr)
        self._rank_z: int = _gf2_rank(hz_arr)
        self._k: int = self._n - self._rank_x - self._rank_z
        if self._k < 0:
            raise ValidationError(
                f"Invalid CSS code parameters: n={self._n}, rank_x={self._rank_x}, "
                f"rank_z={self._rank_z} yields negative k={self._k}."
            )
        self._d: int | None = distance
        self._name: str = name or f"CSS[[{self._n}, {self._k}]]"
        self._lx: np.ndarray | None = None
        self._lz: np.ndarray | None = None
        self._lx_u64: np.ndarray | None = None
        self._lz_u64: np.ndarray | None = None

    @property
    def hx(self) -> np.ndarray:
        """X-stabilizer parity-check matrix (shape ``(m_x, n)``)."""
        return self._hx.copy()

    @property
    def hz(self) -> np.ndarray:
        """Z-stabilizer parity-check matrix (shape ``(m_z, n)``)."""
        return self._hz.copy()

    @property
    def n(self) -> int:
        """Number of physical data qubits."""
        return self._n

    @property
    def num_qubits(self) -> int:
        """Alias for number of physical data qubits ``n``."""
        return self._n

    @property
    def k(self) -> int:
        """Number of encoded logical qubits ``k = n - rank_2(hx) - rank_2(hz)``."""
        return self._k

    @property
    def num_logical_qubits(self) -> int:
        """Alias for number of encoded logical qubits ``k``."""
        return self._k

    @property
    def d(self) -> int | None:
        """Known code distance, if specified."""
        return self._d

    @property
    def rank_x(self) -> int:
        """GF(2) rank of ``hx``."""
        return self._rank_x

    @property
    def rank_z(self) -> int:
        """GF(2) rank of ``hz``."""
        return self._rank_z

    @property
    def m_x(self) -> int:
        """Number of X-stabilizer checks (rows of ``hx``)."""
        return int(self._hx.shape[0])

    @property
    def m_z(self) -> int:
        """Number of Z-stabilizer checks (rows of ``hz``)."""
        return int(self._hz.shape[0])

    @property
    def rate(self) -> float:
        """Encoding rate ``k / n``."""
        return self._k / self._n

    @property
    def encoding_rate(self) -> float:
        """Alias for encoding rate ``k / n``."""
        return self.rate

    @property
    def name(self) -> str:
        return self._name

    def _ensure_logical_operators(self) -> None:
        if self._lx is not None and self._lz is not None:
            return
        if self._k == 0:
            self._lx = np.zeros((0, self._n), dtype=np.uint8)
            self._lz = np.zeros((0, self._n), dtype=np.uint8)
            self._lx_u64 = _pack_rows_u64(self._lx)
            self._lz_u64 = _pack_rows_u64(self._lz)
            return

        ker_hz = _gf2_nullspace(self._hz)
        ker_hx = _gf2_nullspace(self._hx)
        lx_raw = _gf2_quotient_basis(ker_hz, self._hx)
        lz_raw = _gf2_quotient_basis(ker_hx, self._hz)

        # Symplectic pairing: L_X @ L_Z.T == I_k (mod 2)
        gram = _gf2_matmul(lx_raw, lz_raw.T)
        gram_inv = _gf2_invert(gram)
        self._lx = _gf2_matmul(gram_inv, lx_raw)
        self._lz = lz_raw
        self._lx_u64 = _pack_rows_u64(self._lx)
        self._lz_u64 = _pack_rows_u64(self._lz)

    def _apply_check_vec(
        self,
        h_u64: np.ndarray,
        sparse_info: tuple[bool, tuple[tuple[np.ndarray, np.ndarray], ...]],
        vec: np.ndarray,
    ) -> np.ndarray:
        sparse, groups = sparse_info
        if not sparse:
            return _gf2_matvec_packed(h_u64, vec)
        result = np.zeros(h_u64.shape[0], dtype=np.uint8)
        for rows, cols in groups:
            result[rows] = np.bitwise_xor.reduce(vec[cols], axis=-1)
        return result

    def _apply_check_batch(
        self,
        h_u64: np.ndarray,
        sparse_info: tuple[bool, tuple[tuple[np.ndarray, np.ndarray], ...]],
        batch: np.ndarray,
    ) -> np.ndarray:
        sparse, groups = sparse_info
        if not sparse:
            return _gf2_matmul_packed(_pack_rows_u64(batch), h_u64)
        shots, checks = batch.shape[0], h_u64.shape[0]
        budget = resolve_memory_budget_bytes() - shots * checks
        if budget < 0:
            raise ResourceError("CSS syndrome output exceeds the current memory budget.")
        result = np.zeros((shots, checks), dtype=np.uint8)
        for rows, cols in groups:
            # Tile both the shot and check axes. One unusually wide check
            # cannot force padding or determine the layout of all other rows.
            degree = cols.shape[1]
            per_pair = degree + 1
            capacity = budget // per_pair
            if capacity < 1:
                raise ResourceError("CSS syndrome workspace exceeds the current memory budget.")
            row_tile = min(rows.size, capacity)
            for start in range(0, rows.size, row_tile):
                indices = cols[start : start + row_tile]
                nodes = rows[start : start + row_tile]
                shot_tile = max(1, capacity // nodes.size)
                for offset in range(0, shots, shot_tile):
                    stop = min(offset + shot_tile, shots)
                    result[offset:stop, nodes] = np.bitwise_xor.reduce(
                        batch[offset:stop, indices], axis=-1
                    )
        return result

    @property
    def lx(self) -> np.ndarray:
        """Canonical logical X operator basis (shape ``(k, n)``)."""
        self._ensure_logical_operators()
        assert self._lx is not None
        return self._lx.copy()

    @property
    def lz(self) -> np.ndarray:
        """Canonical logical Z operator basis (shape ``(k, n)``)."""
        self._ensure_logical_operators()
        assert self._lz is not None
        return self._lz.copy()

    def logical_operators(self) -> tuple[np.ndarray, np.ndarray]:
        """Return canonical symplectic logical operator bases ``(lx, lz)``."""
        return self.lx, self.lz

    def syndrome_x(self, error_z: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute X-stabilizer syndrome ``(hx @ error_z) % 2`` triggered by Z errors."""
        ez = _validate_binary_vector(error_z, self._n, "error_z")
        if self._hx_sparse is None:
            self._hx_sparse = _build_sparse_check_index(self._hx)
        return self._apply_check_vec(self._hx_u64, self._hx_sparse, ez)

    def syndrome_z(self, error_x: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute Z-stabilizer syndrome ``(hz @ error_x) % 2`` triggered by X errors."""
        ex = _validate_binary_vector(error_x, self._n, "error_x")
        if self._hz_sparse is None:
            self._hz_sparse = _build_sparse_check_index(self._hz)
        return self._apply_check_vec(self._hz_u64, self._hz_sparse, ex)

    def syndrome(
        self,
        error_x: Sequence[int] | np.ndarray,
        error_z: Sequence[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute CSS syndromes ``(syndrome_x, syndrome_z)``.

        - ``syndrome_x = (hx @ error_z) % 2`` detects Z-type Pauli errors.
        - ``syndrome_z = (hz @ error_x) % 2`` detects X-type Pauli errors.
        """
        ex = _validate_binary_vector(error_x, self._n, "error_x")
        ez = _validate_binary_vector(error_z, self._n, "error_z")
        if self._hx_sparse is None:
            self._hx_sparse = _build_sparse_check_index(self._hx)
        if self._hz_sparse is None:
            self._hz_sparse = _build_sparse_check_index(self._hz)
        return (
            self._apply_check_vec(self._hx_u64, self._hx_sparse, ez),
            self._apply_check_vec(self._hz_u64, self._hz_sparse, ex),
        )

    def syndrome_x_batch(self, errors_z: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
        """Compute X-stabilizer syndromes for a batch of Z errors ``(num_shots, n)``."""
        ez = _validate_binary_batch(errors_z, self._n, "errors_z")
        if ez.shape[0] == 0:
            return np.zeros((0, self.m_x), dtype=np.uint8)
        if self._hx_sparse is None:
            self._hx_sparse = _build_sparse_check_index(self._hx)
        return self._apply_check_batch(self._hx_u64, self._hx_sparse, ez)

    def syndrome_z_batch(self, errors_x: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
        """Compute Z-stabilizer syndromes for a batch of X errors ``(num_shots, n)``."""
        ex = _validate_binary_batch(errors_x, self._n, "errors_x")
        if ex.shape[0] == 0:
            return np.zeros((0, self.m_z), dtype=np.uint8)
        if self._hz_sparse is None:
            self._hz_sparse = _build_sparse_check_index(self._hz)
        return self._apply_check_batch(self._hz_u64, self._hz_sparse, ex)

    def syndrome_batch(
        self,
        errors_x: Sequence[Sequence[int]] | np.ndarray,
        errors_z: Sequence[Sequence[int]] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute CSS syndromes ``(syndromes_x, syndromes_z)`` for batches of errors."""
        ex = _validate_binary_batch(errors_x, self._n, "errors_x")
        ez = _validate_binary_batch(errors_z, self._n, "errors_z")
        if ex.shape[0] != ez.shape[0]:
            raise ValidationError(
                f"errors_x and errors_z must have the same batch size; "
                f"got {ex.shape[0]} and {ez.shape[0]}."
            )
        if ex.shape[0] == 0:
            return np.zeros((0, self.m_x), dtype=np.uint8), np.zeros((0, self.m_z), dtype=np.uint8)
        if self._hx_sparse is None:
            self._hx_sparse = _build_sparse_check_index(self._hx)
        if self._hz_sparse is None:
            self._hz_sparse = _build_sparse_check_index(self._hz)
        return (
            self._apply_check_batch(self._hx_u64, self._hx_sparse, ez),
            self._apply_check_batch(self._hz_u64, self._hz_sparse, ex),
        )

    def logical_error_x(self, residual_x: Sequence[int] | np.ndarray) -> np.ndarray:
        """Check which logical X operators are flipped by a residual X error."""
        rx = _validate_binary_vector(residual_x, self._n, "residual_x")
        self._ensure_logical_operators()
        assert self._lz_u64 is not None
        return _gf2_matvec_packed(self._lz_u64, rx)

    def logical_error_z(self, residual_z: Sequence[int] | np.ndarray) -> np.ndarray:
        """Check which logical Z operators are flipped by a residual Z error."""
        rz = _validate_binary_vector(residual_z, self._n, "residual_z")
        self._ensure_logical_operators()
        assert self._lx_u64 is not None
        return _gf2_matvec_packed(self._lx_u64, rz)

    def __repr__(self) -> str:
        d_str = f", {self._d}" if self._d is not None else ""
        return f"{type(self).__name__}([[{self._n}, {self._k}{d_str}]], rate={self.rate:.4f})"


def _parse_monomial_term(term: object, name: str) -> tuple[int, int]:
    """Parse a monomial term ``(i, j)`` or string like ``'x^3'``, ``'y^2'``, ``'x^2*y'``."""
    if isinstance(term, str):
        s = term.strip()
        if not s:
            raise ValidationError(f"{name} contains an empty monomial string.")
        ix = 0
        iy = 0
        for raw_factor in s.split("*"):
            factor = raw_factor.strip()
            if not factor:
                raise ValidationError(f"Invalid monomial string {term!r} in {name}.")
            match = _MONOMIAL_FACTOR_RE.match(factor)
            if match is None:
                raise ValidationError(f"Invalid monomial string {term!r} in {name}.")
            if match.group(1) is not None:
                continue
            var = match.group(2)
            exp = int(match.group(3)) if match.group(3) is not None else 1
            if var == "x":
                ix += exp
            else:
                iy += exp
        return (ix, iy)
    if isinstance(term, (tuple, list)) and len(term) == 2:
        a, b = term
        if (
            isinstance(a, bool)
            or isinstance(b, bool)
            or not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)))
        ):
            raise ValidationError(f"Each term in {name} must be a pair of integers; got {term!r}.")
        return (int(a), int(b))
    raise ValidationError(
        f"Each term in {name} must be an (x_exp, y_exp) integer pair or monomial "
        f"string; got {term!r}."
    )


def _group_algebra_polynomial(
    ell: int,
    m: int,
    terms: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Evaluate ``sum_{(i, j) in terms} x^i y^j (mod 2)`` in ``F_2[x, y]/(x^ell - 1, y^m - 1)``."""
    dim = ell * m
    poly = np.zeros((dim, dim), dtype=np.uint8)
    rx = np.repeat(np.arange(ell, dtype=np.intp), m)
    ry = np.tile(np.arange(m, dtype=np.intp), ell)
    rows = np.arange(dim, dtype=np.intp)
    for ix, iy in terms:
        cols = ((rx + (ix % ell)) % ell) * m + ((ry + (iy % m)) % m)
        poly[rows, cols] ^= np.uint8(1)
    return poly


class BivariateBicycleCode(CSSCode):
    """Bivariate Bicycle (BB) qLDPC code over ``F_2[x, y] / (x^ell - 1, y^m - 1)``.

    Constructs commuting polynomials ``A`` and ``B`` from exponent pairs ``(i, j)``
    representing ``x^i y^j``, and sets:
        ``H_X = [A | B]``, ``H_Z = [B^T | A^T]``.

    """

    def __init__(
        self,
        ell: int,
        m: int,
        a_terms: Iterable[tuple[int, int] | str],
        b_terms: Iterable[tuple[int, int] | str],
        *,
        distance: int | None = None,
        name: str | None = None,
    ) -> None:
        ell_i = _validate_positive_int(ell, "ell", minimum=1)
        m_i = _validate_positive_int(m, "m", minimum=1)
        if isinstance(a_terms, (str, bytes, Mapping)) or isinstance(b_terms, (str, bytes, Mapping)):
            raise ValidationError("a_terms and b_terms must be iterables of monomial terms.")
        try:
            a_list = list(a_terms)
            b_list = list(b_terms)
        except TypeError as exc:
            raise ValidationError(
                "a_terms and b_terms must be iterables of monomial terms."
            ) from exc
        parsed_a = tuple(_parse_monomial_term(t, "a_terms") for t in a_list)
        parsed_b = tuple(_parse_monomial_term(t, "b_terms") for t in b_list)
        if not parsed_a:
            raise ValidationError("a_terms must contain at least one monomial term.")
        if not parsed_b:
            raise ValidationError("b_terms must contain at least one monomial term.")

        a_mat = _group_algebra_polynomial(ell_i, m_i, parsed_a)
        b_mat = _group_algebra_polynomial(ell_i, m_i, parsed_b)
        hx = np.hstack([a_mat, b_mat])
        hz = np.hstack([b_mat.T, a_mat.T])

        self._ell = ell_i
        self._m = m_i
        self._a_terms = parsed_a
        self._b_terms = parsed_b
        self._a_matrix = a_mat
        self._b_matrix = b_mat

        super().__init__(hx, hz, distance=distance, name=name)

    @property
    def ell(self) -> int:
        return self._ell

    @property
    def m(self) -> int:
        return self._m

    @property
    def a_terms(self) -> tuple[tuple[int, int], ...]:
        return self._a_terms

    @property
    def b_terms(self) -> tuple[tuple[int, int], ...]:
        return self._b_terms

    @property
    def a_matrix(self) -> np.ndarray:
        return self._a_matrix.copy()

    @property
    def b_matrix(self) -> np.ndarray:
        return self._b_matrix.copy()


# BP+OSD Decoder (Min-Sum / Sum-Product BP + OSD-0 / OSD-CS)


@dataclass(frozen=True)
class BPOSDResult:
    """Outcome of a BP+OSD decoding call."""

    correction: np.ndarray
    converged_bp: bool
    used_osd: bool
    syndrome_satisfied: bool
    iterations: int
    osd_order: int
    llr_posterior: np.ndarray
    weight: int
    used_lsd: bool = False


@dataclass
class _LsdCluster:
    checks: set[int]
    residual: set[int]
    frontier: list[tuple[int, int]]
    basis: dict[int, tuple[set[int], set[int]]]

    def solve(self):
        remaining = self.residual.copy()
        faults: set[int] = set()
        while remaining:
            pair = self.basis.get(max(remaining))
            if pair is None:
                return None
            column, witness = pair
            remaining ^= column
            faults ^= witness
        return faults


def _lsd_refine_cluster(cluster, solution, by_fault, by_check, rank, costs, order, budget, trials):
    # A dependent column plus its echelon witnesses is a null vector.
    # Do not add columns that touch checks outside this solved cluster.
    candidates = {f for row in cluster.checks for f in by_check[row]}
    nulls = []
    retained = 0
    for fault in sorted(candidates, key=rank.__getitem__):
        column = set(by_fault[fault])
        if not column.issubset(cluster.checks):
            continue
        witness = {fault}
        while column:
            pair = cluster.basis.get(max(column))
            if pair is None:
                break
            column ^= pair[0]
            witness ^= pair[1]
        if not column and witness:
            retained += len(witness) + 1
            if 256 * (retained + 6 * len(candidates)) > budget:
                raise ResourceError("LSD null-space workspace exceeds available memory.")
            nulls.append(witness)
    best = solution
    best_cost = sum(float(costs[f]) for f in sorted(solution))
    for k in range(1, min(order, len(nulls)) + 1):
        for indices in combinations(range(len(nulls)), k):
            if trials[0] is not None:
                if trials[0] == 0:
                    raise ResourceError("LSD refinement trial budget exhausted.")
                trials[0] -= 1
            candidate = solution.copy()
            for i in indices:
                candidate ^= nulls[i]
            cost = sum(float(costs[f]) for f in sorted(candidate))
            if cost < best_cost:
                best, best_cost = candidate, cost
    return best


def _lsd_zero(
    offsets, variables, residual, order, budget, *, costs=None, refine_order=0, max_trials=None
):
    """Localized column growth followed optionally by a cluster-local null-space search."""
    m, n = residual.size, order.size
    # Frontier entries, ownership, sparse adjacency, and cluster metadata.
    base = 512 * (m + n + 1) + 128 * variables.size
    if base > budget:
        raise ResourceError("LSD graph workspace exceeds available memory.")
    by_fault: list[list[int]] = [[] for _ in range(n)]
    by_check = []
    for row in range(m):
        checks = variables[offsets[row] : offsets[row + 1]].tolist()
        by_check.append(checks)
        for fault in checks:
            by_fault[fault].append(row)
    rank = np.empty(n, dtype=np.intp)
    rank[order] = np.arange(n, dtype=np.intp)
    owner = [-1] * m
    selected = bytearray(n)
    clusters = {}
    for row in np.flatnonzero(residual).tolist():
        owner[row] = row
        frontier = [(int(rank[f]), f) for f in by_check[row]]
        heapq.heapify(frontier)
        clusters[row] = _LsdCluster({row}, {row}, frontier, {})
    fill = 0
    for root in list(clusters):
        cluster = clusters.get(root)
        if cluster is None:
            continue
        while cluster.solve() is None and cluster.frontier:
            _, fault = heapq.heappop(cluster.frontier)
            if selected[fault]:
                continue
            selected[fault] = 1
            column = set(by_fault[fault])
            for row in by_fault[fault]:
                other = owner[row]
                if other == root:
                    continue
                if other == -1:
                    owner[row] = root
                    cluster.checks.add(row)
                    for f in by_check[row]:
                        if not selected[f]:
                            heapq.heappush(cluster.frontier, (int(rank[f]), f))
                else:
                    # Old clusters have disjoint check ownership, so their
                    # pivot rows cannot collide. Only the new column needs elimination.
                    merged = clusters.pop(other)
                    for r in merged.checks:
                        owner[r] = root
                    cluster.checks.update(merged.checks)
                    cluster.residual.update(merged.residual)
                    cluster.basis.update(merged.basis)
                    cluster.frontier.extend(merged.frontier)
                    heapq.heapify(cluster.frontier)
            witness = {fault}
            while column:
                pivot = max(column)
                pair = cluster.basis.get(pivot)
                if pair is None:
                    fill += len(column) + len(witness)
                    if base + 256 * fill > budget:
                        raise ResourceError("LSD GF(2) fill exceeds available memory.")
                    cluster.basis[pivot] = column, witness
                    break
                column ^= pair[0]
                witness ^= pair[1]
    correction = np.zeros(n, dtype=np.uint8)
    trials = [max_trials]
    for cluster in clusters.values():
        solution = cluster.solve()
        if solution is not None:
            if refine_order:
                # The base budget already covers Tanner adjacency and transient
                # vectors. Charge retained null witnesses separately.
                solution = _lsd_refine_cluster(
                    cluster,
                    solution,
                    by_fault,
                    by_check,
                    rank,
                    costs,
                    refine_order,
                    budget - base - 256 * fill,
                    trials,
                )
            correction[list(solution)] = 1
    return correction


@dataclass(frozen=True)
class _NumpyTannerLayout:
    # (node indices, edge indices). Each group has a common *actual* degree;
    # no global maximum-degree padding is needed.
    checks: tuple[tuple[np.ndarray, np.ndarray], ...]
    variables: tuple[tuple[np.ndarray, np.ndarray], ...]


def _degree_groups(offsets, edge_order=None):
    degrees = np.diff(offsets)
    nodes = np.flatnonzero(degrees)
    order = nodes[np.argsort(degrees[nodes], kind="stable")]
    if not order.size:
        return ()
    boundaries = np.flatnonzero(np.diff(degrees[order])) + 1
    groups = []
    for group in np.split(order, boundaries):
        degree = int(degrees[group[0]])
        edges = offsets[group, None] + np.arange(degree, dtype=np.intp)
        if edge_order is not None:
            edges = edge_order[edges]
        groups.append((group, edges))
    return tuple(groups)


def _equivalent_fault_groups(checks: np.ndarray, observables: np.ndarray) -> tuple[np.ndarray, ...]:
    """Group independent faults only when both detector and logical effects agree."""
    h_keys = np.packbits(checks.T, axis=1)
    l_keys = np.packbits(observables.T, axis=1)
    groups: dict[tuple[bytes, bytes], list[int]] = {}
    for i, (h_key, l_key) in enumerate(zip(h_keys, l_keys, strict=True)):
        groups.setdefault((h_key.tobytes(), l_key.tobytes()), []).append(i)
    return tuple(np.asarray(group, dtype=np.intp) for group in groups.values())


def _xor_log_probs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Log probabilities of the XOR of two independent binary variables."""
    return np.logaddexp(a[0] + b, a[1] + b[::-1])


@dataclass(frozen=True)
class _FaultParity:
    indices: np.ndarray
    log_prior: np.ndarray
    log_parity: np.ndarray
    log_rest: np.ndarray

    @classmethod
    def from_prior(cls, indices: np.ndarray, prior: np.ndarray) -> _FaultParity:
        llr = prior[indices]
        log_prior = np.stack((-np.logaddexp(0.0, -llr), -np.logaddexp(0.0, llr)), axis=1)
        # Prefix/suffix convolutions avoid cancellation near p=0 or p=1 and
        # compute every leave-one-out parity in linear time.
        prefix = np.empty((indices.size + 1, 2))
        prefix[0] = (0.0, -np.inf)
        for i, term in enumerate(log_prior):
            prefix[i + 1] = _xor_log_probs(prefix[i], term)
        suffix = np.array([0.0, -np.inf])
        rest = np.empty_like(log_prior)
        for i in range(indices.size - 1, -1, -1):
            rest[i] = _xor_log_probs(prefix[i], suffix)
            suffix = _xor_log_probs(log_prior[i], suffix)
        return cls(indices, log_prior, prefix[-1], rest)

    def lift(self, parity: int, posterior: float) -> tuple[np.ndarray, np.ndarray]:
        # Conditional MAP representative; changing this parity needs one
        # flip of the least costly bit because the original priors factorize.
        llrs = self.log_prior[:, 0] - self.log_prior[:, 1]
        correction = (llrs < 0).astype(np.uint8)
        if int(np.bitwise_xor.reduce(correction)) != parity:
            correction[np.argmin(np.abs(llrs))] ^= 1
        log_post = np.array([-np.logaddexp(0.0, -posterior), -np.logaddexp(0.0, posterior)])
        log_ratio = log_post - self.log_parity
        # The graph observes only the group parity. Lift its approximate
        # posterior to individual fault marginals using the original priors.
        marginal = self.log_prior + np.logaddexp(
            self.log_rest + log_ratio[0], self.log_rest[:, ::-1] + log_ratio[1]
        )
        return correction, marginal[:, 0] - marginal[:, 1]


class BPOSDDecoder:
    """Belief Propagation + Ordered Statistics Decoder (BP+OSD) over GF(2).

    Runs LLR-domain iterative Belief Propagation (Normalized Min-Sum or
    Sum-Product). If BP fails to converge to a vector satisfying
    ``H @ e == syndrome (mod 2)``, automatically falls back to Ordered Statistics
    Decoding (OSD-0 or OSD-CS) by ordering columns according to posterior
    reliability and performing GF(2) Gauss-Jordan elimination.

    The Rust backend streams the Tanner edges and parallelizes independent
    syndromes. ``workers`` limits the CPU workers used by that backend.

    If ``logical_observables`` is supplied, identical columns in the combined
    detector and observable matrices are collapsed into parity variables.
    This preserves their joint distribution for independent binary faults.
    The correction and posterior are lifted back to the original fault space.
    Without logical information no degeneracy is assumed.

    Optional relay_memory is a sequence of scalar strengths (one per leg)
    or a (legs, faults) array of disordered strengths. Each leg updates its
    channel bias using the previous marginal (DMem-BP), resets edge messages
    and passes final marginals forward. relay_iterations specifies the limits
    per leg (default max_iter); relay_solutions controls how many successful
    legs are sought before selecting the lowest original channel cost.
    OSD remains the default fallback if no leg finds a valid correction.
    Set osd_method="lsd_0" for serial reliability-ordered localized GF(2)
    cluster growth instead of a global dense elimination. Set
    osd_method="lsd_cs" to enumerate combinations of up to osd_order local
    null-space generators in each solved cluster, minimizing independent
    channel cost without changing the syndrome. This is not a global
    maximum-likelihood decoder. lsd_max_trials optionally bounds the total
    combinations per syndrome; exceeding it raises ResourceError.
    """

    def __init__(
        self,
        h_matrix: Sequence[Sequence[int]] | np.ndarray,
        *,
        max_iter: int = 50,
        osd_order: int = 0,
        bp_method: str = "min_sum",
        ms_scaling_factor: float = 0.625,
        error_rate: float = 0.01,
        osd_method: str = "osd_cs",
        lsd_max_trials: int | None = None,
        backend: str = "auto",
        workers: int | None = None,
        logical_observables: Sequence[Sequence[int]] | np.ndarray | None = None,
        relay_memory: Sequence[float] | np.ndarray | None = None,
        relay_iterations: Sequence[int] | None = None,
        relay_solutions: int = 1,
    ) -> None:
        h_arr = _validate_binary_matrix(h_matrix, "h_matrix")
        max_iter_i = _validate_positive_int(max_iter, "max_iter", minimum=1)
        osd_order_i = _validate_positive_int(osd_order, "osd_order", minimum=0)
        thread_limit = 0 if workers is None else _validate_positive_int(workers, "workers")
        if backend not in ("auto", "rust", "python"):
            raise ValidationError("backend must be 'auto', 'rust', or 'python'.")
        native_kernel = _rust.tanner_kernel if relay_memory is None else _rust.tanner_relay_kernel
        if backend == "rust" and native_kernel() is None:
            raise BackendError("The requested Rust BP decoder is unavailable.")
        if max(max_iter_i, thread_limit) > np.iinfo(np.intp).max:
            raise ValidationError("max_iter and workers must fit a platform integer.")

        if not isinstance(bp_method, str) or bp_method not in {"min_sum", "sum_product"}:
            raise ValidationError(
                f"bp_method must be 'min_sum' or 'sum_product'; got {bp_method!r}."
            )
        if not isinstance(osd_method, str) or osd_method not in {
            "osd_0",
            "osd_cs",
            "lsd_0",
            "lsd_cs",
        }:
            raise ValidationError(
                f"osd_method must be 'osd_0', 'osd_cs', 'lsd_0' or 'lsd_cs'; got {osd_method!r}."
            )
        if osd_method == "lsd_0" and osd_order_i:
            raise ValidationError("lsd_0 requires osd_order=0.")
        if lsd_max_trials is not None:
            lsd_max_trials = _validate_positive_int(lsd_max_trials, "lsd_max_trials")
            if osd_method != "lsd_cs":
                raise ValidationError("lsd_max_trials requires osd_method='lsd_cs'.")
            if lsd_max_trials > np.iinfo(np.uintp).max:
                raise ValidationError("lsd_max_trials must fit a platform integer.")
        if backend == "rust" and osd_method in {"lsd_0", "lsd_cs"}:
            lsd_kernel = (
                _rust.tanner_lsd_refine_kernel
                if osd_method == "lsd_cs" and osd_order_i
                else _rust.tanner_lsd_kernel
            )
            if lsd_kernel() is None:
                raise BackendError("The requested Rust LSD decoder is unavailable.")
        if isinstance(ms_scaling_factor, bool) or not isinstance(
            ms_scaling_factor, (int, float, np.integer, np.floating)
        ):
            raise ValidationError("ms_scaling_factor must be a float in (0, 1].")
        ms_scale = float(ms_scaling_factor)
        if not (0.0 < ms_scale <= 1.0) or not math.isfinite(ms_scale):
            raise ValidationError(f"ms_scaling_factor must be in (0, 1]; got {ms_scale}.")

        if isinstance(error_rate, bool) or not isinstance(
            error_rate, (int, float, np.integer, np.floating)
        ):
            raise ValidationError("error_rate must be a float in (0, 0.5).")
        err_p = float(error_rate)
        if not (0.0 < err_p < 0.5) or not math.isfinite(err_p):
            raise ValidationError(f"error_rate must be strictly in (0, 0.5); got {err_p}.")

        self._h: np.ndarray = h_arr
        self._m: int = int(h_arr.shape[0])
        self._n: int = int(h_arr.shape[1])
        self._max_iter: int = max_iter_i
        self._osd_order: int = osd_order_i
        self._bp_method: str = bp_method
        self._ms_scaling_factor: float = ms_scale
        self._error_rate: float = err_p
        self._osd_method: str = osd_method
        self._lsd_max_trials = lsd_max_trials
        self._backend = backend
        self._workers = thread_limit
        self._relay_memory = None
        self._relay_iterations = None
        self._relay_solutions = _validate_positive_int(relay_solutions, "relay_solutions")
        if relay_memory is None:
            if relay_iterations is not None or self._relay_solutions != 1:
                raise ValidationError("relay_iterations and relay_solutions require relay_memory.")
        else:
            try:
                raw = np.asarray(relay_memory)
                if raw.dtype.kind not in "iuf" or raw.ndim not in (1, 2) or not raw.shape[0]:
                    raise ValueError
                if raw.ndim == 2 and raw.shape[1] != self._n:
                    raise ValueError
                strengths = raw.astype(np.float64, copy=False)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError(
                    "relay_memory must be a nonempty real vector or (legs, faults) matrix."
                ) from exc
            if not np.isfinite(strengths).all():
                raise ValidationError("relay_memory strengths must be finite.")
            legs = strengths.shape[0]
            if self._relay_solutions > legs:
                raise ValidationError("relay_solutions cannot exceed the number of relay legs.")
            if legs * self._n * 8 > resolve_memory_budget_bytes():
                raise ResourceError("Relay memory schedule exceeds available memory.")
            self._relay_memory = np.array(
                np.broadcast_to(strengths[:, None], (legs, self._n))
                if strengths.ndim == 1
                else strengths,
                copy=True,
                order="C",
            )
            if relay_iterations is None:
                limits = (max_iter_i,) * legs
            else:
                try:
                    limits = tuple(
                        _validate_positive_int(v, "relay_iterations") for v in relay_iterations
                    )
                except TypeError as exc:
                    raise ValidationError(
                        "relay_iterations must be a sequence of integers."
                    ) from exc
                if len(limits) != legs:
                    raise ValidationError("relay_iterations must have one limit per leg.")
            if sum(limits) > np.iinfo(np.intp).max:
                raise ValidationError("Total relay iterations must fit a platform integer.")
            self._relay_iterations = np.asarray(limits, dtype=np.intp)

        # Precompute flat CSR / edge-list Tanner graph structure once per decoder
        edge_checks, edge_vars = np.nonzero(h_arr)
        self._edge_vars: np.ndarray = edge_vars.astype(np.intp)
        self._num_edges: int = int(edge_checks.size)

        check_degrees = np.bincount(edge_checks, minlength=self._m)
        self._check_ptr: np.ndarray = np.empty(self._m + 1, dtype=np.intp)
        self._check_ptr[0] = 0
        np.cumsum(check_degrees, out=self._check_ptr[1:])

        self._default_prior_llr: np.ndarray = np.full(
            self._n, math.log1p(-err_p) - math.log(err_p), dtype=np.float64
        )

        self._reduced_decoder: BPOSDDecoder | None = None
        self._fault_groups: tuple[np.ndarray, ...] = ()
        self._representatives = np.empty(0, dtype=np.intp)
        if logical_observables is not None:
            logical = _validate_binary_matrix(
                logical_observables, "logical_observables", allow_empty_rows=True
            )
            if logical.shape[1] != self._n:
                raise ValidationError("logical_observables must have one column per fault.")
            groups = _equivalent_fault_groups(h_arr, logical)
            if self._relay_memory is not None:
                # Distinct memory schedules are part of the decoding graph's
                # parameters. Only merge equivalent faults with equal schedules.
                compatible = []
                for group in groups:
                    partitions = {}
                    for i in group:
                        key = tuple(self._relay_memory[:, i])
                        partitions.setdefault(key, []).append(i)
                    compatible.extend(np.asarray(g, dtype=np.intp) for g in partitions.values())
                groups = tuple(compatible)
            if len(groups) < self._n:
                representatives = np.array([group[0] for group in groups], dtype=np.intp)
                self._fault_groups = groups
                self._representatives = representatives
                self._reduced_decoder = BPOSDDecoder(
                    h_arr[:, representatives],
                    max_iter=max_iter_i,
                    osd_order=osd_order_i,
                    bp_method=bp_method,
                    ms_scaling_factor=ms_scale,
                    error_rate=err_p,
                    osd_method=osd_method,
                    lsd_max_trials=lsd_max_trials,
                    backend=backend,
                    workers=workers,
                    relay_memory=(
                        None
                        if self._relay_memory is None
                        else self._relay_memory[:, representatives]
                    ),
                    relay_iterations=self._relay_iterations,
                    relay_solutions=self._relay_solutions,
                )

    def _reduce_prior(self, prior: np.ndarray) -> tuple[np.ndarray, dict[int, _FaultParity]]:
        reduced = prior[self._representatives]
        parities = {}
        for i, group in enumerate(self._fault_groups):
            if group.size > 1:
                parity = _FaultParity.from_prior(group, prior)
                parities[i] = parity
                reduced[i] = parity.log_parity[0] - parity.log_parity[1]
        return reduced, parities

    def _lift_result(self, result: BPOSDResult, parities: dict[int, _FaultParity]) -> BPOSDResult:
        correction = np.empty(self._n, dtype=np.uint8)
        posterior = np.empty(self._n, dtype=np.float64)
        correction[self._representatives] = result.correction
        posterior[self._representatives] = result.llr_posterior
        for i, parity in parities.items():
            correction[parity.indices], posterior[parity.indices] = parity.lift(
                int(result.correction[i]), float(result.llr_posterior[i])
            )
        return replace(
            result, correction=correction, llr_posterior=posterior, weight=int(correction.sum())
        )

    @cached_property
    def _nonempty_checks(self):
        return np.flatnonzero(np.diff(self._check_ptr))

    @cached_property
    def _numpy_layout(self):
        """Degree-grouped incidence tables with storage linear in the Tanner graph."""
        var_degrees = np.bincount(self._edge_vars, minlength=self._n)
        var_ptr = np.concatenate(([0], np.cumsum(var_degrees, dtype=np.intp)))
        order = np.argsort(self._edge_vars, kind="stable")
        return _NumpyTannerLayout(
            _degree_groups(self._check_ptr),
            _degree_groups(var_ptr, order),
        )

    @property
    def h_matrix(self) -> np.ndarray:
        return self._h.copy()

    @property
    def num_checks(self) -> int:
        return self._m

    @property
    def num_bits(self) -> int:
        return self._n

    @property
    def max_iter(self) -> int:
        return self._max_iter

    @property
    def osd_order(self) -> int:
        return self._osd_order

    @property
    def backend(self) -> str:
        """Active CPU backend for the BP sweeps."""
        requested = getattr(self, "_backend", "auto")
        kernel = (
            _rust.tanner_kernel
            if getattr(self, "_relay_memory", None) is None
            else _rust.tanner_relay_kernel
        )
        return "rust" if requested != "python" and kernel() is not None else "python"

    def _native_bp(self, syndromes, prior):
        if self.backend == "rust":
            memory = getattr(self, "_relay_memory", None)
            kernel = _rust.tanner_kernel() if memory is None else _rust.tanner_relay_kernel()
            return _rust.tanner_decode(
                kernel,
                self._check_ptr,
                self._edge_vars,
                syndromes,
                prior,
                iterations=self._max_iter,
                workers=getattr(self, "_workers", 0),
                scale=self._ms_scaling_factor,
                sum_product=self._bp_method == "sum_product",
                relay_memory=memory,
                relay_iterations=getattr(self, "_relay_iterations", None),
                relay_solutions=getattr(self, "_relay_solutions", 1),
            )
        return None

    def _syndrome_fast(self, error: np.ndarray) -> np.ndarray:
        """Compute ``(H @ error) % 2`` using the precomputed sparse Tanner graph."""
        syndrome = np.zeros(self._m, dtype=np.uint8)
        checks = self._nonempty_checks
        if checks.size:
            syndrome[checks] = np.bitwise_xor.reduceat(
                error[self._edge_vars], self._check_ptr[checks]
            )
        return syndrome

    def _compute_channel_llrs(
        self,
        error_rate: float | None,
        channel_probs: Sequence[float] | np.ndarray | None,
    ) -> np.ndarray:
        if error_rate is not None and channel_probs is not None:
            raise ValidationError("Specify at most one of error_rate or channel_probs, not both.")
        if channel_probs is not None:
            if isinstance(channel_probs, (str, bytes, Mapping)):
                raise ValidationError("channel_probs must be a 1D sequence of probabilities.")
            if isinstance(channel_probs, Sequence) and not isinstance(channel_probs, np.ndarray):
                if any(isinstance(v, (bool, np.bool_)) for v in channel_probs):
                    raise ValidationError("channel_probs entries must be floats, not booleans.")
            try:
                raw_probs = np.asarray(channel_probs)
            except (TypeError, ValueError) as exc:
                raise ValidationError("channel_probs must be a 1D numeric array.") from exc
            if (
                raw_probs.dtype == np.bool_
                or np.issubdtype(raw_probs.dtype, np.complexfloating)
                or not np.issubdtype(raw_probs.dtype, np.number)
            ):
                raise ValidationError(
                    f"channel_probs must contain finite real values; got dtype {raw_probs.dtype}."
                )
            probs = raw_probs.astype(np.float64, copy=False)
            if probs.ndim != 1 or probs.shape[0] != self._n:
                raise ValidationError(
                    f"channel_probs must be a 1D array of length {self._n}; got shape "
                    f"{probs.shape}."
                )
            if np.any(~np.isfinite(probs)) or np.any(probs <= 0.0) or np.any(probs >= 1.0):
                raise ValidationError(
                    "channel_probs entries must be finite and strictly in (0, 1)."
                )
            return np.log1p(-probs) - np.log(probs)
        if error_rate is None:
            return self._default_prior_llr.copy()
        if isinstance(error_rate, bool) or not isinstance(
            error_rate, (int, float, np.integer, np.floating)
        ):
            raise ValidationError(
                f"error_rate must be a real float in (0, 0.5); got {type(error_rate).__name__}."
            )
        p = float(error_rate)
        if not (0.0 < p < 0.5) or not math.isfinite(p):
            raise ValidationError(f"error_rate must be strictly in (0, 0.5); got {p}.")
        return np.full(self._n, math.log1p(-p) - math.log(p), dtype=np.float64)

    def _run_bp(
        self,
        syndrome: np.ndarray,
        prior_llr: np.ndarray,
    ) -> tuple[np.ndarray, bool, int, np.ndarray]:
        """Run the shared decoder on a single syndrome."""
        hard, converged, iterations, post = self._run_bp_batch(syndrome[None, :], prior_llr)
        return hard[0], bool(converged[0]), int(iterations[0]), post[0]

    def _run_bp_batch(
        self,
        syndromes: np.ndarray,
        prior_llr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Dispatch one bounded BP decode or a configured relay ensemble."""
        if syndromes.shape[0]:
            native = self._native_bp(syndromes, prior_llr)
            if native is not None:
                return native
        if getattr(self, "_relay_memory", None) is None or not self._num_edges:
            return self._run_bp_leg(syndromes, prior_llr)
        return self._run_relay_python(syndromes, prior_llr)

    def _run_relay_python(self, syndromes, prior):
        batch, n = syndromes.shape[0], self._n
        budget = (
            resolve_memory_budget_bytes()
            - self._relay_memory.nbytes
            - self._relay_iterations.nbytes
        )
        output_bytes = batch * (9 * n + np.dtype(np.intp).itemsize + 1)
        # Reserve the permanent output, active marginals, routing arrays and
        # one full leg's edge/node workspace. Stream syndrome tiles.
        layout_bytes = 64 * (self._num_edges + self._m + n)
        per_shot = 128 * self._num_edges + 128 * (self._m + n) + 256
        available = budget - output_bytes - layout_bytes
        if output_bytes > budget or (batch and available < per_shot):
            raise ResourceError("Relay BP workspace exceeds available memory.")
        hard = np.zeros((batch, n), dtype=np.uint8)
        posterior = np.empty((batch, n), dtype=np.float64)
        counts = np.zeros(batch, dtype=np.intp)
        converged = np.zeros(batch, dtype=bool)
        if not batch:
            return hard, converged, counts, posterior
        tile = min(batch, available // per_shot)
        for start in range(0, batch, tile):
            stop = min(batch, start + tile)
            rows = stop - start
            active = np.arange(start, stop, dtype=np.intp)
            prev = np.broadcast_to(prior, (rows, n)).copy()
            found = np.zeros(rows, dtype=np.intp)
            best_cost = np.full(rows, np.inf)
            leg_budget = budget - output_bytes - rows * (32 * n + 64)
            for gamma, limit in zip(self._relay_memory, self._relay_iterations, strict=True):
                corr, done, steps, post = self._run_bp_leg(
                    syndromes[active],
                    prior,
                    memory=gamma,
                    initial=prev,
                    limit=int(limit),
                    available_budget=leg_budget,
                )
                counts[active] += steps
                local = active - start
                cost = corr @ prior
                replace_best = (found[local] == 0) | (done & (cost < best_cost[local]))
                hard[active[replace_best]] = corr[replace_best]
                posterior[active[replace_best]] = post[replace_best]
                improved = done & replace_best
                best_cost[local[improved]] = cost[improved]
                found[local] += done
                keep = found[local] < self._relay_solutions
                if not keep.any():
                    break
                active, prev = active[keep], post[keep]
            converged[start:stop] = found > 0
        return hard, converged, counts, posterior

    def _run_bp_leg(
        self, syndromes, prior_llr, *, memory=None, initial=None, limit=None, available_budget=None
    ):
        """Stream active syndrome tiles for one memory or ordinary BP leg."""
        batch_size = syndromes.shape[0]
        n, m, edges = self._n, self._m, self._num_edges
        limit = self._max_iter if limit is None else limit
        budget = resolve_memory_budget_bytes() if available_budget is None else available_budget
        output_bytes = batch_size * (9 * n + np.dtype(np.intp).itemsize + 1)
        if output_bytes > budget:
            raise ResourceError("BP decoder outputs exceed available memory.")
        hard_out = np.zeros((batch_size, n), dtype=np.uint8)
        conv_out = np.zeros(batch_size, dtype=np.bool_)
        iters_out = np.full(batch_size, limit, dtype=np.intp)
        post_out = np.empty((batch_size, n), dtype=np.float64)
        if not batch_size:
            return hard_out, conv_out, iters_out, post_out

        if edges == 0:
            hard_out[:] = prior_llr < 0.0
            conv_out[:] = ~np.any(syndromes, axis=1)
            iters_out[:] = 0
            post_out[:] = prior_llr
            return hard_out, conv_out, iters_out, post_out

        # Both construction and execution fit the same host budget. Workspace
        # scales with actual edges, nodes and active syndromes, not max degree.
        layout_bytes = 64 * (edges + m + n)
        per_shot = 128 * edges + 64 * (m + n)
        available = budget - output_bytes - layout_bytes
        if available < per_shot:
            raise ResourceError("BP Tanner graph workspace exceeds available memory.")
        tile = min(batch_size, available // per_shot)
        layout = self._numpy_layout
        use_min_sum = self._bp_method == "min_sum"
        scale = self._ms_scaling_factor
        edge_vars = self._edge_vars
        nonempty = self._nonempty_checks

        for offset in range(0, batch_size, tile):
            active_idx = np.arange(offset, min(batch_size, offset + tile), dtype=np.intp)
            active_syn = syndromes[active_idx]
            syn_sign = np.where(active_syn == 0, 1.0, -1.0)
            q = np.broadcast_to(prior_llr[edge_vars], (active_idx.size, edges)).copy()
            prev = initial[active_idx] if memory is not None else None
            for iteration in range(1, limit + 1):
                r = np.empty_like(q)
                for checks, idx in layout.checks:
                    degree = idx.shape[1]
                    signs = syn_sign[:, checks, None]
                    if degree == 1:
                        r[:, idx] = signs * (scale * 50.0 if use_min_sum else 36.0)
                        continue
                    msgs = q[:, idx]
                    if use_min_sum:
                        abs_msgs = np.abs(msgs)
                        msg_sign = np.where(msgs >= 0.0, 1.0, -1.0)
                        total_sign = signs * np.prod(msg_sign, axis=-1, keepdims=True)
                        first = np.argmin(abs_msgs, axis=-1, keepdims=True)
                        minimum = np.take_along_axis(abs_msgs, first, axis=-1)
                        np.put_along_axis(abs_msgs, first, np.inf, axis=-1)
                        second = np.min(abs_msgs, axis=-1, keepdims=True)
                        mags = np.broadcast_to(minimum, msgs.shape).copy()
                        np.put_along_axis(mags, first, second, axis=-1)
                        r[:, idx] = scale * total_sign * msg_sign * mags
                    else:
                        vals = np.tanh(np.clip(0.5 * msgs, -18.0, 18.0))
                        prefix = np.ones_like(vals)
                        suffix = np.ones_like(vals)
                        np.cumprod(vals[..., :-1], axis=-1, out=prefix[..., 1:])
                        suffix[..., :-1] = np.cumprod(vals[..., :0:-1], axis=-1)[..., ::-1]
                        prod = np.clip(signs * prefix * suffix, -1 + 1e-12, 1 - 1e-12)
                        r[:, idx] = 2.0 * np.arctanh(prod)

                if memory is None:
                    posterior = np.broadcast_to(prior_llr, (active_idx.size, n)).copy()
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        posterior = prior_llr + memory * (prev - prior_llr)
                for variables, idx in layout.variables:
                    posterior[:, variables] += r[:, idx].sum(axis=-1)
                if memory is not None and not np.isfinite(posterior).all():
                    raise NumericalError("Nonfinite marginal in the relay BP decoder.")
                hard = (posterior < 0.0).astype(np.uint8)
                syn_hat = np.zeros((active_idx.size, m), dtype=np.uint8)
                syn_hat[:, nonempty] = np.bitwise_xor.reduceat(
                    hard[:, edge_vars], self._check_ptr[nonempty], axis=1
                )
                done = np.all(syn_hat == active_syn, axis=1)
                if np.any(done):
                    finished = active_idx[done]
                    hard_out[finished], post_out[finished] = hard[done], posterior[done]
                    conv_out[finished], iters_out[finished] = True, iteration
                if iteration == limit:
                    hard_out[active_idx], post_out[active_idx] = hard, posterior
                    break
                keep = ~done
                if not np.any(keep):
                    break
                active_idx, active_syn, syn_sign = (
                    active_idx[keep],
                    active_syn[keep],
                    syn_sign[keep],
                )
                if memory is not None:
                    prev = posterior[keep]
                q = np.clip(posterior[keep][:, edge_vars] - r[keep], -50.0, 50.0)
        return hard_out, conv_out, iters_out, post_out

    def _run_lsd(self, syndrome, prior_llr, posterior_llr):
        # Shift by the independent prior MAP assignment: a negative prior
        # indicates a more-likely-than-not fault, not an invalid probability.
        baseline = (prior_llr < 0).astype(np.uint8)
        residual = syndrome ^ self._syndrome_fast(baseline)
        order = np.argsort(np.where(baseline, -posterior_llr, posterior_llr), kind="stable")
        budget = resolve_memory_budget_bytes()
        refine_order = min(self._osd_order, self._n) if self._osd_method == "lsd_cs" else 0
        costs = np.abs(prior_llr) if refine_order else None
        get_kernel = _rust.tanner_lsd_refine_kernel if refine_order else _rust.tanner_lsd_kernel
        kernel = get_kernel() if self.backend == "rust" else None
        if kernel is not None:
            flips = _rust.tanner_lsd(
                kernel,
                self._check_ptr,
                self._edge_vars,
                residual,
                order,
                budget,
                costs=costs,
                refine_order=refine_order,
                max_trials=self._lsd_max_trials,
            )
        elif self._backend == "rust":
            raise BackendError("The requested Rust LSD decoder is unavailable.")
        else:
            flips = _lsd_zero(
                self._check_ptr,
                self._edge_vars,
                residual,
                order,
                budget,
                costs=costs,
                refine_order=refine_order,
                max_trials=self._lsd_max_trials,
            )
        correction = baseline ^ flips
        return correction, bool(np.array_equal(self._syndrome_fast(correction), syndrome))

    def _batch_lsd_corrections(self, syndromes, prior, posts, active, failed):
        """Yield row-indexed native corrections with bounded temporary arrays."""
        if (
            self.backend != "rust"
            or self._osd_method not in {"lsd_0", "lsd_cs"}
            or failed.size < 2
            or _rust.tanner_lsd_batch_kernel() is None
        ):
            return
        baseline = (prior < 0).astype(np.uint8)
        baseline_syndrome = self._syndrome_fast(baseline)
        refine_order = min(self._osd_order, self._n) if self._osd_method == "lsd_cs" else 0
        costs = np.abs(prior) if refine_order else None
        budget = min(resolve_memory_budget_bytes(), np.iinfo(np.uintp).max)
        base = 512 * (self._m + self._n + 1) + 128 * self._edge_vars.size
        # Reserve indexed syndrome rows, shifted posterior, sort indices,
        # sorting scratch and results. The shared graph is admitted natively.
        row_bytes = 4 * self._m + 48 * self._n + 256
        rows = (budget - base) // (2 * row_bytes)
        if rows < 2:
            return
        for start in range(0, failed.size, rows):
            indices = failed[start : start + rows]
            residuals = syndromes[active[indices]] ^ baseline_syndrome
            orders = np.argsort(
                np.where(baseline, -posts[indices], posts[indices]), axis=1, kind="stable"
            )
            try:
                flips = _rust.tanner_lsd_batch(
                    self._check_ptr,
                    self._edge_vars,
                    residuals,
                    orders,
                    budget - indices.size * row_bytes + indices.size * self._n,
                    workers=self._workers,
                    costs=costs,
                    refine_order=refine_order,
                    max_trials=self._lsd_max_trials,
                )
            except ResourceError as exc:
                if "workspace" not in str(exc):
                    raise
                # A single very wide cluster may need the full memory
                # budget. Let the original serial-native path handle it.
                continue
            flips ^= baseline
            for idx, correction in zip(indices, flips, strict=True):
                yield int(idx), correction

    def _postprocess(self, syndrome, prior, posterior):
        if self._osd_method in {"lsd_0", "lsd_cs"}:
            return self._run_lsd(syndrome, prior, posterior)
        return self._run_osd(syndrome, prior, posterior)

    def _run_osd(
        self,
        syndrome: np.ndarray,
        prior_llr: np.ndarray,
        posterior_llr: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Run Ordered Statistics Decoding (OSD-0 or OSD-CS) over GF(2)."""
        order = np.argsort(posterior_llr, kind="stable")
        n = self._n
        aug = np.empty((self._m, n + 1), dtype=np.uint8)
        aug[:, :n] = self._h[:, order]
        aug[:, n] = syndrome

        rref, pivot_cols = _gf2_rref_impl(aug, max_pivot_col=n)

        rank = len(pivot_cols)
        consistent = not np.any(rref[rank:, n])

        pivot_idx = np.array(pivot_cols, dtype=np.intp)
        pivot_set = set(pivot_cols)
        free_cols = [c for c in range(n) if c not in pivot_set]
        free_idx = np.array(free_cols, dtype=np.intp)

        s_tilde = rref[:rank, n].copy()
        r_free = rref[:rank, free_idx] if free_idx.size > 0 else np.zeros((rank, 0), dtype=np.uint8)

        # OSD-0 baseline: choose the prior MAP assignment on free columns.
        # In particular, independent faults with p > 0.5 must not be set to zero.
        pivot_orig = order[pivot_idx]
        free_orig = order[free_idx]
        pivot_costs = prior_llr[pivot_orig]
        free_costs = prior_llr[free_orig]

        free_base = (free_costs < 0.0).astype(np.uint8)
        if np.any(free_base):
            s_tilde ^= (r_free @ free_base) & 1
        # The constant contribution of the baseline free assignment cancels
        # when comparing candidates. Each flip costs the absolute prior LLR.
        free_costs = np.abs(free_costs)
        best_e_pivot = s_tilde.copy()
        best_free_flips: tuple[int, ...] = ()
        best_cost = float(np.dot(best_e_pivot, pivot_costs))

        # Vectorized OSD-CS combination sweep when osd_order >= 1 and osd_method == "osd_cs"
        if self._osd_method == "osd_cs" and self._osd_order >= 1 and free_idx.size > 0:
            num_free = int(free_idx.size)

            # Stream candidates instead of constructing a second rank-by-width
            # matrix and quadratic arrays of pair indices. The tile is a
            # workspace preference, not a limit on the candidates examined.
            from ..compute.kernel import resolve_memory_budget_bytes

            budget = resolve_memory_budget_bytes()
            tile = max(1, min(num_free, budget // (16 * max(1, rank) + 48)))

            def consider(candidates, costs, first, second=None):
                nonlocal best_e_pivot, best_free_flips, best_cost
                for rel in np.flatnonzero(costs < best_cost - 1e-12):
                    cost = float(costs[rel])
                    if cost < best_cost - 1e-12:
                        best_cost = cost
                        best_e_pivot = candidates[:, rel].copy()
                        index = first + int(rel)
                        best_free_flips = (index,) if second is None else (second, index)

            for start in range(0, num_free, tile):
                end = min(start + tile, num_free)
                cands = s_tilde[:, None] ^ r_free[:, start:end]
                costs = pivot_costs @ cands + free_costs[start:end]
                consider(cands, costs, start)

            if self._osd_order >= 2:
                limit = min(self._osd_order, num_free)
                for i in range(limit - 1):
                    first_candidate = s_tilde ^ r_free[:, i]
                    for start in range(i + 1, limit, tile):
                        end = min(start + tile, limit)
                        cands = first_candidate[:, None] ^ r_free[:, start:end]
                        costs = pivot_costs @ cands + free_costs[i] + free_costs[start:end]
                        consider(cands, costs, start, i)

        correction = np.zeros(n, dtype=np.uint8)
        correction[pivot_orig] = best_e_pivot
        correction[free_orig] = free_base
        for f_pos in best_free_flips:
            correction[free_orig[f_pos]] ^= 1

        satisfied = bool(consistent and np.array_equal(self._syndrome_fast(correction), syndrome))
        return correction, satisfied

    def decode(
        self,
        syndrome: Sequence[int] | np.ndarray,
        *,
        error_rate: float | None = None,
        channel_probs: Sequence[float] | np.ndarray | None = None,
    ) -> BPOSDResult:
        """Decode a binary syndrome vector into an estimated GF(2) error vector."""
        syn = _validate_binary_vector(syndrome, self._m, "syndrome")
        prior_llr = self._compute_channel_llrs(error_rate, channel_probs)
        if self._reduced_decoder is not None:
            reduced, parities = self._reduce_prior(prior_llr)
            return self._lift_result(self._reduced_decoder._decode_prior(syn, reduced), parities)
        return self._decode_prior(syn, prior_llr)

    def _decode_prior(self, syn: np.ndarray, prior_llr: np.ndarray) -> BPOSDResult:
        if not np.any(syn) and np.all(prior_llr >= 0.0):
            return BPOSDResult(
                correction=np.zeros(self._n, dtype=np.uint8),
                converged_bp=True,
                used_osd=False,
                syndrome_satisfied=True,
                iterations=0,
                osd_order=0,
                llr_posterior=prior_llr,
                weight=0,
            )

        bp_corr, converged, iters, posterior = self._run_bp(syn, prior_llr)
        if converged:
            return BPOSDResult(
                correction=bp_corr,
                converged_bp=True,
                used_osd=False,
                syndrome_satisfied=True,
                iterations=iters,
                osd_order=0,
                llr_posterior=posterior,
                weight=int(np.sum(bp_corr)),
            )

        osd_corr, satisfied = self._postprocess(syn, prior_llr, posterior)
        effective_order = self._osd_order if self._osd_method in {"osd_cs", "lsd_cs"} else 0
        return BPOSDResult(
            correction=osd_corr,
            converged_bp=False,
            used_osd=self._osd_method in {"osd_0", "osd_cs"},
            used_lsd=self._osd_method in {"lsd_0", "lsd_cs"},
            syndrome_satisfied=satisfied,
            iterations=iters,
            osd_order=effective_order,
            llr_posterior=posterior,
            weight=int(np.sum(osd_corr)),
        )

    def decode_batch(
        self,
        syndromes: Sequence[Sequence[int]] | np.ndarray,
        *,
        error_rate: float | None = None,
        channel_probs: Sequence[float] | np.ndarray | None = None,
    ) -> list[BPOSDResult]:
        """Decode a batch of binary syndrome vectors ``(num_shots, m)``."""
        syn_batch = _validate_binary_batch(syndromes, self._m, "syndromes")
        prior_llr = self._compute_channel_llrs(error_rate, channel_probs)
        if self._reduced_decoder is not None:
            reduced, parities = self._reduce_prior(prior_llr)
            return [
                self._lift_result(result, parities)
                for result in self._reduced_decoder._decode_batch_prior(syn_batch, reduced)
            ]
        return self._decode_batch_prior(syn_batch, prior_llr)

    def _decode_batch_prior(
        self, syn_batch: np.ndarray, prior_llr: np.ndarray
    ) -> list[BPOSDResult]:
        num_shots = syn_batch.shape[0]
        if num_shots == 0:
            return []

        results: list[BPOSDResult | None] = [None] * num_shots
        all_nonneg_prior = bool(np.all(prior_llr >= 0.0))
        if all_nonneg_prior:
            is_zero = ~np.any(syn_batch, axis=1)
        else:
            is_zero = np.zeros(num_shots, dtype=np.bool_)

        for idx in np.flatnonzero(is_zero).tolist():
            results[idx] = BPOSDResult(
                correction=np.zeros(self._n, dtype=np.uint8),
                converged_bp=True,
                used_osd=False,
                syndrome_satisfied=True,
                iterations=0,
                osd_order=0,
                llr_posterior=prior_llr.copy(),
                weight=0,
            )

        active_indices = np.flatnonzero(~is_zero)
        if active_indices.size > 0:
            bp_corrs, bp_convs, bp_iters, bp_posts = self._run_bp_batch(
                syn_batch[active_indices], prior_llr
            )
            bp_weights = bp_corrs.sum(axis=1)
            batch_lsd = dict(
                self._batch_lsd_corrections(
                    syn_batch, prior_llr, bp_posts, active_indices, np.flatnonzero(~bp_convs)
                )
            )
            effective_order = self._osd_order if self._osd_method in {"osd_cs", "lsd_cs"} else 0
            for local_i, global_i in enumerate(active_indices.tolist()):
                if bp_convs[local_i]:
                    corr = bp_corrs[local_i]
                    results[global_i] = BPOSDResult(
                        correction=corr,
                        converged_bp=True,
                        used_osd=False,
                        syndrome_satisfied=True,
                        iterations=int(bp_iters[local_i]),
                        osd_order=0,
                        llr_posterior=bp_posts[local_i],
                        weight=int(bp_weights[local_i]),
                    )
                else:
                    post = bp_posts[local_i]
                    if local_i in batch_lsd:
                        osd_corr = batch_lsd.pop(local_i)
                        satisfied = bool(
                            np.array_equal(self._syndrome_fast(osd_corr), syn_batch[global_i])
                        )
                    else:
                        osd_corr, satisfied = self._postprocess(
                            syn_batch[global_i], prior_llr, post
                        )
                    results[global_i] = BPOSDResult(
                        correction=osd_corr,
                        converged_bp=False,
                        used_osd=self._osd_method in {"osd_0", "osd_cs"},
                        used_lsd=self._osd_method in {"lsd_0", "lsd_cs"},
                        syndrome_satisfied=satisfied,
                        iterations=int(bp_iters[local_i]),
                        osd_order=effective_order,
                        llr_posterior=post,
                        weight=int(np.sum(osd_corr)),
                    )

        return [r for r in results if r is not None]


# Syndrome Extraction Circuit Compilation (OpenQML Native IR)


def _schedule_bipartite_edges(h_matrix: np.ndarray) -> list[list[tuple[int, int]]]:
    """Greedy edge-coloring schedule of (check_idx, data_idx) pairs into parallel layers."""
    edges: list[tuple[int, int]] = []
    checks, datas = np.nonzero(h_matrix)
    for c, d in zip(checks.tolist(), datas.tolist(), strict=False):
        edges.append((c, d))

    layers: list[list[tuple[int, int]]] = []
    used_checks: list[set[int]] = []
    used_datas: list[set[int]] = []

    for c, d in edges:
        placed = False
        for layer, uc, ud in zip(layers, used_checks, used_datas, strict=False):
            if c not in uc and d not in ud:
                layer.append((c, d))
                uc.add(c)
                ud.add(d)
                placed = True
                break
        if not placed:
            layers.append([(c, d)])
            used_checks.append({c})
            used_datas.append({d})
    return layers


def compile_qldpc_syndrome_circuit(
    code: CSSCode,
    *,
    rounds: int = 1,
    include_measurements: bool = True,
    reset_ancillas: bool = True,
) -> Circuit:
    """Compile a CSS / qLDPC syndrome extraction schedule into an OpenQML ``Circuit``.

    Qubit layout:
        - ``0 .. n - 1``: data qubits
        - ``n .. n + m_x - 1``: X-stabilizer ancilla qubits
        - ``n + m_x .. n + m_x + m_z - 1``: Z-stabilizer ancilla qubits

    In each round:
        1. Optional ancilla reset (for ``round_idx > 0`` when ``reset_ancillas=True``).
        2. X-check extraction: ``H`` on X-ancillas, edge-colored ``CX(x_anc, data)``,
           then ``H`` on X-ancillas.
        3. Z-check extraction: edge-colored ``CX(data, z_anc)``.
        4. Optional ancilla measurements into distinct classical bits per round.
    """
    if not isinstance(code, CSSCode):
        raise ValidationError(f"code must be a CSSCode instance; got {type(code).__name__}.")
    rounds_i = _validate_positive_int(rounds, "rounds", minimum=1)
    if not isinstance(include_measurements, bool):
        raise ValidationError("include_measurements must be a bool.")
    if not isinstance(reset_ancillas, bool):
        raise ValidationError("reset_ancillas must be a bool.")

    n = code.n
    m_x = code.m_x
    m_z = code.m_z
    num_qubits = n + m_x + m_z
    checks_per_round = m_x + m_z
    num_clbits = rounds_i * checks_per_round if include_measurements else 0

    x_layers = _schedule_bipartite_edges(code.hx)
    z_layers = _schedule_bipartite_edges(code.hz)

    ops: list[Operation] = []
    for r in range(rounds_i):
        if r > 0 and reset_ancillas:
            for anc in range(n, num_qubits):
                ops.append(Operation("reset", (anc,)))

        # X-stabilizer extraction: H -> CX(ancilla -> data) -> H
        for i in range(m_x):
            ops.append(Operation("h", (n + i,)))
        for layer in x_layers:
            for c_idx, d_idx in layer:
                ops.append(Operation("cx", (n + c_idx, d_idx)))
        for i in range(m_x):
            ops.append(Operation("h", (n + i,)))

        # Z-stabilizer extraction: CX(data -> ancilla)
        for layer in z_layers:
            for c_idx, d_idx in layer:
                ops.append(Operation("cx", (d_idx, n + m_x + c_idx)))

        # Syndrome measurements
        if include_measurements:
            cbit_offset = r * checks_per_round
            for i in range(m_x):
                ops.append(Operation("measure", (n + i,), clbits=(cbit_offset + i,)))
            for j in range(m_z):
                ops.append(Operation("measure", (n + m_x + j,), clbits=(cbit_offset + m_x + j,)))

    return Circuit(num_qubits=num_qubits, operations=tuple(ops), num_clbits=num_clbits)
