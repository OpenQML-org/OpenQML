"""Quantum LDPC (qLDPC), Bivariate Bicycle Codes, and BP+OSD decoding.

Pure-NumPy implementation of CSS quantum error-correcting codes, IBM-style
Bivariate Bicycle (BB) codes over the group algebra F_2[x, y]/(x^l - 1, y^m - 1),
Belief Propagation with Ordered Statistics Decoding (BP+OSD-0 / OSD-CS),
and syndrome extraction circuit compilation to OpenQML native IR.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, Operation

__all__ = [
    "CSSCode",
    "BivariateBicycleCode",
    "BPOSDResult",
    "BPOSDDecoder",
    "compile_qldpc_syndrome_circuit",
]

_MONOMIAL_FACTOR_RE = re.compile(r"^(?:(1)|([xy])(?:\^(-?\d+))?)$")


# Exact GF(2) linear algebra primitives (pure NumPy)


def _validate_binary_matrix(matrix: object, name: str) -> np.ndarray:
    """Validate and convert an array-like object to a 2D binary uint8 array."""
    try:
        arr = np.asarray(matrix)
    except Exception as exc:
        raise ValidationError(f"{name} must be a 2D binary matrix.") from exc
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be a 2D matrix; got ndim={arr.ndim}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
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


def _validate_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {ival}.")
    return ival


def _gf2_rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute the Reduced Row Echelon Form (RREF) of a binary matrix over GF(2)."""
    mat = np.array(matrix, dtype=np.uint8, copy=True) & 1
    rows, cols = mat.shape
    pivots: list[int] = []
    row = 0
    for col in range(cols):
        if row >= rows:
            break
        nonzero = np.nonzero(mat[row:, col])[0]
        if nonzero.size == 0:
            continue
        pivot_row = row + int(nonzero[0])
        if pivot_row != row:
            mat[[row, pivot_row]] = mat[[pivot_row, row]]
        # Eliminate column entries in all other rows simultaneously
        mask = mat[:, col] == 1
        mask[row] = False
        if np.any(mask):
            mat[mask] ^= mat[row]
        pivots.append(col)
        row += 1
    return mat, pivots


def _gf2_rank(matrix: np.ndarray) -> int:
    """Compute exact rank over GF(2)."""
    _, pivots = _gf2_rref(matrix)
    return len(pivots)


def _gf2_nullspace(matrix: np.ndarray) -> np.ndarray:
    """Return a basis for the right nullspace {v : M v = 0 mod 2} as row vectors."""
    rref, pivots = _gf2_rref(matrix)
    n_cols = matrix.shape[1]
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis = np.zeros((len(free_cols), n_cols), dtype=np.uint8)
    for idx, free_col in enumerate(free_cols):
        basis[idx, free_col] = 1
        for r_idx, p_col in enumerate(pivots):
            basis[idx, p_col] = rref[r_idx, free_col]
    return basis


def _gf2_invert(matrix: np.ndarray) -> np.ndarray:
    """Invert a square full-rank binary matrix over GF(2)."""
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValidationError(f"Expected square matrix for GF(2) inversion; got {matrix.shape}.")
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    aug = np.hstack([matrix.astype(np.uint8, copy=True) & 1, np.eye(n, dtype=np.uint8)])
    rref, pivots = _gf2_rref(aug)
    if len(pivots) < n or pivots[n - 1] >= n:
        raise ValidationError("Matrix is singular over GF(2) and cannot be inverted.")
    return rref[:, n:].copy()


def _gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact binary matrix multiplication over GF(2)."""
    return ((a.astype(np.int64) @ b.astype(np.int64)) & 1).astype(np.uint8)


def _gf2_quotient_basis(ker_basis: np.ndarray, sub_matrix: np.ndarray) -> np.ndarray:
    """Construct a basis of span(ker_basis) / rowspace(sub_matrix) over GF(2)."""
    n_cols = sub_matrix.shape[1]
    rref_sub, pivots_sub = _gf2_rref(sub_matrix)
    basis_rows = [rref_sub[i].copy() for i in range(len(pivots_sub))]
    pivot_cols = list(pivots_sub)

    selected: list[np.ndarray] = []
    for vec in ker_basis:
        reduced = vec.copy()
        for row_vec, p_col in zip(basis_rows, pivot_cols, strict=False):
            if reduced[p_col]:
                reduced ^= row_vec
        if np.any(reduced):
            selected.append(vec.copy())
            new_pivot = int(np.nonzero(reduced)[0][0])
            # Maintain triangular/pivot invariant for fast incremental reduction
            for idx, existing in enumerate(basis_rows):
                if existing[new_pivot]:
                    basis_rows[idx] = existing ^ reduced
            basis_rows.append(reduced)
            pivot_cols.append(new_pivot)

    if not selected:
        return np.zeros((0, n_cols), dtype=np.uint8)
    return np.vstack(selected).astype(np.uint8)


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
        comm = _gf2_matmul(hx_arr, hz_arr.T)
        if np.any(comm):
            raise ValidationError("CSS orthogonality condition failed: hx @ hz.T != 0 (mod 2).")
        if distance is not None:
            distance = _validate_positive_int(distance, "distance", minimum=1)
        if name is not None and not isinstance(name, str):
            raise ValidationError(f"name must be a string or None; got {type(name).__name__}.")

        self._hx: np.ndarray = hx_arr
        self._hz: np.ndarray = hz_arr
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
        return _gf2_matmul(self._hx, ez)

    def syndrome_z(self, error_x: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute Z-stabilizer syndrome ``(hz @ error_x) % 2`` triggered by X errors."""
        ex = _validate_binary_vector(error_x, self._n, "error_x")
        return _gf2_matmul(self._hz, ex)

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
        return _gf2_matmul(self._hx, ez), _gf2_matmul(self._hz, ex)

    def logical_error_x(self, residual_x: Sequence[int] | np.ndarray) -> np.ndarray:
        """Check which logical X operators are flipped by a residual X error."""
        rx = _validate_binary_vector(residual_x, self._n, "residual_x")
        return _gf2_matmul(self.lz, rx)

    def logical_error_z(self, residual_z: Sequence[int] | np.ndarray) -> np.ndarray:
        """Check which logical Z operators are flipped by a residual Z error."""
        rz = _validate_binary_vector(residual_z, self._n, "residual_z")
        return _gf2_matmul(self.lx, rz)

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


def _cyclic_shift_matrix(size: int, power: int) -> np.ndarray:
    """Construct ``S_size ** power`` where ``(S_size)_{i, (i+1) % size} = 1``."""
    shift = power % size
    mat = np.zeros((size, size), dtype=np.uint8)
    idx = np.arange(size)
    mat[idx, (idx + shift) % size] = 1
    return mat


def _group_algebra_polynomial(
    ell: int,
    m: int,
    terms: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Evaluate ``sum_{(i, j) in terms} x^i y^j (mod 2)`` in ``F_2[x, y]/(x^ell - 1, y^m - 1)``."""
    dim = ell * m
    poly = np.zeros((dim, dim), dtype=np.uint8)
    for ix, iy in terms:
        sx = _cyclic_shift_matrix(ell, ix)
        sy = _cyclic_shift_matrix(m, iy)
        poly ^= np.kron(sx, sy).astype(np.uint8)
    return poly


class BivariateBicycleCode(CSSCode):
    """Bivariate Bicycle (BB) qLDPC code over ``F_2[x, y] / (x^ell - 1, y^m - 1)``.

    Constructs commuting polynomials ``A`` and ``B`` from exponent pairs ``(i, j)``
    representing ``x^i y^j``, and sets:
        ``H_X = [A | B]``, ``H_Z = [B^T | A^T]``.

    Includes built-in presets for IBM's ``[[72, 12, 6]]`` code and
    ``[[144, 12, 12]]`` Gross code (Bravyi et al., Nature 2024).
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

    @classmethod
    def code_72_12_6(cls) -> BivariateBicycleCode:
        """Construct the ``[[72, 12, 6]]`` Bivariate Bicycle code (``ell=6, m=6``)."""
        return cls(
            ell=6,
            m=6,
            a_terms=((3, 0), (0, 1), (0, 2)),
            b_terms=((0, 3), (1, 0), (2, 0)),
            distance=6,
            name="BB[[72, 12, 6]]",
        )

    @classmethod
    def gross_code(cls) -> BivariateBicycleCode:
        """Construct the ``[[144, 12, 12]]`` Gross code (``ell=12, m=6``)."""
        return cls(
            ell=12,
            m=6,
            a_terms=((3, 0), (0, 1), (0, 2)),
            b_terms=((0, 3), (1, 0), (2, 0)),
            distance=12,
            name="Gross[[144, 12, 12]]",
        )

    @classmethod
    def code_144_12_12(cls) -> BivariateBicycleCode:
        """Alias for ``BivariateBicycleCode.gross_code()`` (``[[144, 12, 12]]``)."""
        return cls.gross_code()

    @classmethod
    def from_preset(cls, preset: str) -> BivariateBicycleCode:
        """Create a built-in Bivariate Bicycle code by preset name."""
        if not isinstance(preset, str):
            raise ValidationError(f"preset must be a string; got {type(preset).__name__}.")
        key = preset.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"72_12_6", "bb_72_12_6", "[[72,12,6]]", "72"}:
            return cls.code_72_12_6()
        if key in {"144_12_12", "bb_144_12_12", "gross", "gross_code", "[[144,12,12]]", "144"}:
            return cls.gross_code()
        raise ValidationError(
            f"Unknown Bivariate Bicycle preset {preset!r}. "
            "Supported presets: '72_12_6', '144_12_12' / 'gross'."
        )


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


class BPOSDDecoder:
    """Belief Propagation + Ordered Statistics Decoder (BP+OSD) over GF(2).

    Runs LLR-domain iterative Belief Propagation (Normalized Min-Sum or
    Sum-Product). If BP fails to converge to a vector satisfying
    ``H @ e == syndrome (mod 2)``, automatically falls back to Ordered Statistics
    Decoding (OSD-0 or OSD-CS) by ordering columns according to posterior
    reliability and performing GF(2) Gauss-Jordan elimination.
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
    ) -> None:
        h_arr = _validate_binary_matrix(h_matrix, "h_matrix")
        max_iter_i = _validate_positive_int(max_iter, "max_iter", minimum=1)
        osd_order_i = _validate_positive_int(osd_order, "osd_order", minimum=0)

        if not isinstance(bp_method, str) or bp_method not in {"min_sum", "sum_product"}:
            raise ValidationError(
                f"bp_method must be 'min_sum' or 'sum_product'; got {bp_method!r}."
            )
        if not isinstance(osd_method, str) or osd_method not in {"osd_0", "osd_cs"}:
            raise ValidationError(f"osd_method must be 'osd_0' or 'osd_cs'; got {osd_method!r}.")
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

        # Precompute Tanner graph incidence structure
        edge_checks, edge_vars = np.nonzero(h_arr)
        self._edge_checks: np.ndarray = edge_checks.astype(np.intp)
        self._edge_vars: np.ndarray = edge_vars.astype(np.intp)
        self._num_edges: int = int(edge_checks.size)

        # Group edge indices by check node for fast message passing
        self._check_edge_groups: list[np.ndarray] = [
            np.nonzero(self._edge_checks == c)[0] for c in range(self._m)
        ]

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
            return np.log((1.0 - probs) / probs)
        if error_rate is None:
            p = self._error_rate
        else:
            if isinstance(error_rate, bool) or not isinstance(
                error_rate, (int, float, np.integer, np.floating)
            ):
                raise ValidationError(
                    f"error_rate must be a real float in (0, 0.5); got {type(error_rate).__name__}."
                )
            p = float(error_rate)
        if not (0.0 < p < 0.5) or not math.isfinite(p):
            raise ValidationError(f"error_rate must be strictly in (0, 0.5); got {p}.")
        return np.full(self._n, math.log((1.0 - p) / p), dtype=np.float64)

    def _run_bp(
        self,
        syndrome: np.ndarray,
        prior_llr: np.ndarray,
    ) -> tuple[np.ndarray, bool, int, np.ndarray]:
        """Run LLR-domain BP on the Tanner graph."""
        if self._num_edges == 0:
            hard = (prior_llr < 0.0).astype(np.uint8)
            sat = bool(not np.any(syndrome))
            return hard, sat, 0, prior_llr.copy()

        # Signs for check syndrome: +1 if s_c == 0 else -1
        syn_signs = np.where(syndrome == 0, 1.0, -1.0)
        q_v2c = prior_llr[self._edge_vars].copy()
        r_c2v = np.zeros(self._num_edges, dtype=np.float64)
        posterior = prior_llr.copy()
        hard = np.zeros(self._n, dtype=np.uint8)

        use_min_sum = self._bp_method == "min_sum"
        scale = self._ms_scaling_factor

        for iteration in range(1, self._max_iter + 1):
            # 1. Check-to-variable update
            if use_min_sum:
                for c, edges in enumerate(self._check_edge_groups):
                    deg = edges.size
                    if deg == 0:
                        continue
                    msgs = q_v2c[edges]
                    abs_msgs = np.abs(msgs)
                    signs = np.where(msgs >= 0.0, 1.0, -1.0)
                    total_sign = syn_signs[c] * float(np.prod(signs))
                    if deg == 1:
                        r_c2v[edges[0]] = syn_signs[c] * scale * 50.0
                        continue
                    # Find first and second smallest magnitudes
                    first_idx = int(np.argmin(abs_msgs))
                    min1 = abs_msgs[first_idx]
                    tmp = abs_msgs.copy()
                    tmp[first_idx] = np.inf
                    min2 = float(np.min(tmp))
                    mags = np.full(deg, min1, dtype=np.float64)
                    mags[first_idx] = min2
                    r_c2v[edges] = scale * (total_sign * signs) * mags
            else:
                # Sum-Product (tanh rule)
                tanh_vals = np.tanh(np.clip(0.5 * q_v2c, -18.0, 18.0))
                for c, edges in enumerate(self._check_edge_groups):
                    deg = edges.size
                    if deg == 0:
                        continue
                    vals = tanh_vals[edges]
                    if deg == 1:
                        r_c2v[edges[0]] = syn_signs[c] * 36.0
                        continue
                    # Prefix/suffix products avoid division by zero
                    prefix = np.ones(deg, dtype=np.float64)
                    suffix = np.ones(deg, dtype=np.float64)
                    for i in range(1, deg):
                        prefix[i] = prefix[i - 1] * vals[i - 1]
                    for i in range(deg - 2, -1, -1):
                        suffix[i] = suffix[i + 1] * vals[i + 1]
                    prod_excl = np.clip(syn_signs[c] * prefix * suffix, -1.0 + 1e-12, 1.0 - 1e-12)
                    r_c2v[edges] = 2.0 * np.arctanh(prod_excl)

            # 2. Posterior LLR & hard decision
            posterior = prior_llr.copy()
            np.add.at(posterior, self._edge_vars, r_c2v)
            hard = (posterior < 0.0).astype(np.uint8)

            if np.array_equal(_gf2_matmul(self._h, hard), syndrome):
                return hard, True, iteration, posterior

            # 3. Variable-to-check update
            q_v2c = np.clip(posterior[self._edge_vars] - r_c2v, -50.0, 50.0)

        return hard, False, self._max_iter, posterior

    def _run_osd(
        self,
        syndrome: np.ndarray,
        prior_llr: np.ndarray,
        posterior_llr: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Run Ordered Statistics Decoding (OSD-0 or OSD-CS) over GF(2)."""
        # Order qubits from most likely error (lowest posterior LLR) to least likely
        order = np.argsort(posterior_llr, kind="stable")
        h_perm = self._h[:, order]
        aug = np.hstack([h_perm, syndrome.reshape(-1, 1)]).astype(np.uint8)

        rows, total_cols = aug.shape
        n = self._n
        pivot_cols: list[int] = []
        row = 0
        for col in range(n):
            if row >= rows:
                break
            nonzero = np.nonzero(aug[row:, col])[0]
            if nonzero.size == 0:
                continue
            pivot_row = row + int(nonzero[0])
            if pivot_row != row:
                aug[[row, pivot_row]] = aug[[pivot_row, row]]
            mask = aug[:, col] == 1
            mask[row] = False
            if np.any(mask):
                aug[mask] ^= aug[row]
            pivot_cols.append(col)
            row += 1

        rank = len(pivot_cols)
        consistent = not np.any(aug[rank:, n])

        pivot_idx = np.array(pivot_cols, dtype=np.intp)
        pivot_set = set(pivot_cols)
        free_cols = [c for c in range(n) if c not in pivot_set]
        free_idx = np.array(free_cols, dtype=np.intp)

        s_tilde = aug[:rank, n].copy()
        r_free = aug[:rank, free_idx] if free_idx.size > 0 else np.zeros((rank, 0), dtype=np.uint8)

        # OSD-0 baseline: e_free = 0, e_pivot = s_tilde
        pivot_orig = order[pivot_idx]
        free_orig = order[free_idx]
        pivot_costs = prior_llr[pivot_orig]
        free_costs = prior_llr[free_orig]

        best_e_pivot = s_tilde.copy()
        best_free_flips: tuple[int, ...] = ()
        best_cost = float(np.dot(best_e_pivot, pivot_costs))

        # OSD-CS combination sweep when osd_order >= 1 and osd_method == "osd_cs"
        if self._osd_method == "osd_cs" and self._osd_order >= 1 and free_idx.size > 0:
            num_free = int(free_idx.size)
            # Weight-1 flips across all free bits
            for i in range(num_free):
                cand_pivot = s_tilde ^ r_free[:, i]
                cost = float(np.dot(cand_pivot, pivot_costs)) + float(free_costs[i])
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_e_pivot = cand_pivot
                    best_free_flips = (i,)

            # Weight-2 flips across the top min(osd_order, num_free) least-reliable free bits
            if self._osd_order >= 2:
                limit = min(self._osd_order, num_free)
                for i in range(limit):
                    base_pivot = s_tilde ^ r_free[:, i]
                    c_i = float(free_costs[i])
                    for j in range(i + 1, limit):
                        cand_pivot = base_pivot ^ r_free[:, j]
                        cost = float(np.dot(cand_pivot, pivot_costs)) + c_i + float(free_costs[j])
                        if cost < best_cost - 1e-12:
                            best_cost = cost
                            best_e_pivot = cand_pivot
                            best_free_flips = (i, j)

        correction = np.zeros(n, dtype=np.uint8)
        correction[pivot_orig] = best_e_pivot
        for f_pos in best_free_flips:
            correction[free_orig[f_pos]] = 1

        satisfied = bool(consistent and np.array_equal(_gf2_matmul(self._h, correction), syndrome))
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

        osd_corr, satisfied = self._run_osd(syn, prior_llr, posterior)
        effective_order = 0 if self._osd_method == "osd_0" else self._osd_order
        return BPOSDResult(
            correction=osd_corr,
            converged_bp=False,
            used_osd=True,
            syndrome_satisfied=satisfied,
            iterations=iters,
            osd_order=effective_order,
            llr_posterior=posterior,
            weight=int(np.sum(osd_corr)),
        )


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
