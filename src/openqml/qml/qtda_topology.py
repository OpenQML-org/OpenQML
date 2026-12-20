"""Quantum Topological Data Analysis (QTDA) and Combinatorial Hodge Laplacian Engine.

Pure-NumPy/SciPy and OpenQML IR/Simulator persistent topological feature extraction
and combinatorial Hodge-Laplacian spectral analysis:

- ``SimplicialComplex``: Vietoris-Rips simplicial complexes up to 3-simplices
  (vertices, edges, triangles, tetrahedra), oriented sparse/dense boundary operators
  :math:`\\partial_1, \\partial_2, \\partial_3`, and chain-complex verification
  :math:`\\partial_1 \\partial_2 = 0`, :math:`\\partial_2 \\partial_3 = 0`.
- ``QuantumHodgeLaplacian``: symmetric positive semi-definite combinatorial Hodge
  Laplacians :math:`\\Delta_0, \\Delta_1, \\Delta_2`, Betti numbers :math:`\\beta_0, \\beta_1,
  \\beta_2`,
  heat-kernel traces :math:`\\mathrm{Tr}(e^{-t \\Delta_k})`, thermal density matrices
  :math:`\\rho_k(t)`, von Neumann spectral entropy, and OpenQML evolution circuits
  :math:`U_k(t) = e^{-i t \\Delta_k}` simulated via ``openqml.sim.dense.statevector``.
- ``PersistentTopologyReport``: immutable multi-scale filtration report containing
  persistent Betti curves, heat-kernel traces, spectral entropies, spectral gaps,
  Euler characteristics, and a rigid-motion-invariant fingerprint vector.
- ``QuantumTopologicalFeatureExtractor``: multi-scale Vietoris-Rips filtration
  with :math:`O(d) \\ltimes \\mathbb{R}^d` rigid-motion invariance verification.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..sim.dense import statevector

__all__ = [
    "SimplicialComplex",
    "PersistentTopologyReport",
    "QuantumHodgeLaplacian",
    "QuantumTopologicalFeatureExtractor",
]

_MOD_PRIME = 2_147_483_647  # 2^31 - 1 (Mersenne prime for exact sparse rank)
_LARGE_SPARSE_BETTI_DIM = 512
_LARGE_SPARSE_GAP_DIM = 200

_SP_SPARSE: Any = None
_SP_CSGRAPH: Any = None
_SP_SPLINALG: Any = None
_SP_DISTANCE: Any = None


def _get_scipy_sparse() -> Any:
    global _SP_SPARSE
    if _SP_SPARSE is None:
        import scipy.sparse as sp

        _SP_SPARSE = sp
    return _SP_SPARSE


def _get_scipy_csgraph() -> Any:
    global _SP_CSGRAPH
    if _SP_CSGRAPH is None:
        import scipy.sparse.csgraph as csgraph

        _SP_CSGRAPH = csgraph
    return _SP_CSGRAPH


def _get_scipy_splinalg() -> Any:
    global _SP_SPLINALG
    if _SP_SPLINALG is None:
        import scipy.sparse.linalg as splinalg

        _SP_SPLINALG = splinalg
    return _SP_SPLINALG


def _get_scipy_distance() -> Any:
    global _SP_DISTANCE
    if _SP_DISTANCE is None:
        import scipy.spatial.distance as distance

        _SP_DISTANCE = distance
    return _SP_DISTANCE


def _validate_positive_int(
    value: Any,
    name: str,
    *,
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {value!r}.")
    out = int(value)
    if out < min_value:
        raise ValidationError(f"{name} must be >= {min_value}; got {out}.")
    if max_value is not None and out > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {out}.")
    return out


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        raise ValidationError(f"{name} must be a real finite number; got {value!r}.")
    out = float(value)
    if not np.isfinite(out):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    if strictly_positive and out <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {out}.")
    if min_value is not None and out < min_value:
        raise ValidationError(f"{name} must be >= {min_value}; got {out}.")
    if max_value is not None and out > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {out}.")
    return out


def _validate_point_cloud(points: Any, name: str = "points") -> np.ndarray:
    raw = np.asarray(points)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_:
        raise ValidationError(f"{name} must contain real numeric values; got dtype {raw.dtype}.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True, order="C")
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be convertible to a 2D float array.") from exc
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValidationError(
            f"{name} must be a non-empty 2D array of shape (n_points, dim); got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains NaN or Inf values.")
    return arr


def _validate_float_sequence(
    values: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    min_value: float = 0.0,
) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise ValidationError(
            f"{name} must be a sequence of real numbers; got {type(values).__name__}."
        )
    try:
        seq = list(values)
    except TypeError as exc:
        raise ValidationError(f"{name} must be an iterable of real numbers.") from exc
    if len(seq) == 0:
        raise ValidationError(f"{name} must be non-empty.")
    cleaned = [
        _validate_finite_float(
            item,
            f"{name}[{idx}]",
            min_value=None if strictly_positive else min_value,
            strictly_positive=strictly_positive,
        )
        for idx, item in enumerate(seq)
    ]
    return np.asarray(cleaned, dtype=np.float64)


def _pairwise_euclidean_pdist(points: np.ndarray) -> np.ndarray:
    """Compute condensed upper-triangular pairwise Euclidean distances safely."""
    n = points.shape[0]
    if n < 2:
        return np.zeros((0,), dtype=np.float64)
    raw_scale = float(np.max(np.abs(points))) if points.size > 0 else 0.0
    if raw_scale == 0.0:
        return np.zeros((n * (n - 1) // 2,), dtype=np.float64)

    pdist = _get_scipy_distance().pdist
    if raw_scale > 1e100 or raw_scale < 1e-100:
        pts_s = points / raw_scale
        pts_s = pts_s - np.mean(pts_s, axis=0, keepdims=True)
        sub_scale = float(np.max(np.abs(pts_s)))
        if sub_scale == 0.0:
            return np.zeros((n * (n - 1) // 2,), dtype=np.float64)
        with np.errstate(over="ignore"):
            return pdist(pts_s, metric="euclidean") * raw_scale

    pts = points - np.mean(points, axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(pts))) if pts.size > 0 else 0.0
    if max_abs == 0.0:
        return np.zeros((n * (n - 1) // 2,), dtype=np.float64)
    if max_abs > 1e100 or max_abs < 1e-100:
        pts_s = pts / max_abs
        with np.errstate(over="ignore"):
            return pdist(pts_s, metric="euclidean") * max_abs
    return pdist(pts, metric="euclidean")


def _pairwise_euclidean_distances(points: np.ndarray) -> np.ndarray:
    """Compute a strictly symmetric pairwise Euclidean distance matrix without cancellation or
    overflow.
    """
    n = points.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)
    condensed = _pairwise_euclidean_pdist(points)
    return _get_scipy_distance().squareform(condensed)


def _sparse_integer_rank(csc_mat: Any, prime: int = _MOD_PRIME) -> int:
    """Compute exact rank of an integer sparse CSC boundary matrix via sparse column reduction."""
    n_rows, n_cols = csc_mat.shape
    if n_rows == 0 or n_cols == 0 or csc_mat.nnz == 0:
        return 0
    indptr = csc_mat.indptr
    indices = csc_mat.indices
    data = csc_mat.data
    pivots: list[dict[int, int] | None] = [None] * n_rows
    rank = 0
    for c in range(n_cols):
        start = int(indptr[c])
        end = int(indptr[c + 1])
        if start == end:
            continue
        col: dict[int, int] = {}
        for idx in range(start, end):
            v = int(data[idx]) % prime
            if v:
                col[int(indices[idx])] = v
        while col:
            pr = max(col)
            pv = col[pr]
            piv_col = pivots[pr]
            if piv_col is None:
                if pv != 1:
                    inv = pow(pv, prime - 2, prime)
                    col = {r: (v * inv) % prime for r, v in col.items()}
                pivots[pr] = col
                rank += 1
                break
            for r, v in piv_col.items():
                nv = (col.get(r, 0) - pv * v) % prime
                if nv:
                    col[r] = nv
                else:
                    col.pop(r, None)
    return rank


def _householder_state_prep_unitary(state: np.ndarray) -> np.ndarray:
    """Construct an exact unitary U in U(N) such that U |0> = |state>."""
    vec = np.asarray(state, dtype=np.complex128).ravel()
    dim = vec.shape[0]
    if dim == 0 or not np.all(np.isfinite(vec)):
        raise ValidationError("initial_state must be a non-empty finite vector.")
    max_abs = float(np.max(np.abs(vec)))
    if max_abs <= 0.0:
        raise ValidationError("initial_state must have strictly positive finite norm.")
    scaled = vec / max_abs
    norm = float(np.linalg.norm(scaled))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValidationError("initial_state must have strictly positive finite norm.")
    psi = scaled / norm

    phase = 1.0 + 0.0j if abs(psi[0]) == 0.0 else psi[0] / abs(psi[0])
    psi_tilde = np.conj(phase) * psi
    e0 = np.zeros(dim, dtype=np.complex128)
    e0[0] = 1.0
    v = e0 - psi_tilde
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-14:
        return phase * np.eye(dim, dtype=np.complex128)
    u = v / v_norm
    householder = np.eye(dim, dtype=np.complex128) - 2.0 * np.outer(u, np.conj(u))
    return phase * householder


class SimplicialComplex:
    """Oriented abstract simplicial complex up to 3-simplices (vertices, edges, triangles,
    tetrahedra).
    """

    def __init__(
        self,
        num_vertices: int,
        edges: Sequence[tuple[int, int]] = (),
        triangles: Sequence[tuple[int, int, int]] = (),
        tetrahedra: Sequence[tuple[int, int, int, int]] = (),
        *,
        radius: float | None = None,
    ) -> None:
        n_v = _validate_positive_int(num_vertices, "num_vertices", min_value=1)
        if radius is not None:
            radius = _validate_finite_float(radius, "radius", min_value=0.0)

        if isinstance(edges, (str, bytes)):
            raise ValidationError("edges must be a sequence of (u, v) vertex pairs.")
        if isinstance(triangles, (str, bytes)):
            raise ValidationError("triangles must be a sequence of (i, j, k) vertex triples.")
        if isinstance(tetrahedra, (str, bytes)):
            raise ValidationError("tetrahedra must be a sequence of (i, j, k, l) vertex 4-tuples.")

        edge_set: set[tuple[int, int]] = set()
        for raw_edge in edges:
            try:
                u, v = raw_edge
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"Each edge must be a 2-tuple of vertex indices; got {raw_edge!r}."
                ) from exc
            ui = _validate_positive_int(u, "edge vertex", min_value=0, max_value=n_v - 1)
            vi = _validate_positive_int(v, "edge vertex", min_value=0, max_value=n_v - 1)
            if ui == vi:
                raise ValidationError(f"Self-loop edge ({ui}, {vi}) is not a valid 1-simplex.")
            edge_set.add((ui, vi) if ui < vi else (vi, ui))

        tri_set: set[tuple[int, int, int]] = set()
        for raw_tri in triangles:
            try:
                i, j, k = raw_tri
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"Each triangle must be a 3-tuple of vertex indices; got {raw_tri!r}."
                ) from exc
            ii = _validate_positive_int(i, "triangle vertex", min_value=0, max_value=n_v - 1)
            ji = _validate_positive_int(j, "triangle vertex", min_value=0, max_value=n_v - 1)
            ki = _validate_positive_int(k, "triangle vertex", min_value=0, max_value=n_v - 1)
            if len({ii, ji, ki}) != 3:
                raise ValidationError(
                    f"Degenerate triangle ({ii}, {ji}, {ki}) is not a valid 2-simplex."
                )
            tri = tuple(sorted((ii, ji, ki)))
            a, b, c = tri
            if (a, b) not in edge_set or (a, c) not in edge_set or (b, c) not in edge_set:
                raise ValidationError(
                    f"Simplicial closure violated: triangle {tri} requires edges "
                    f"{(a, b)}, {(a, c)}, {(b, c)}."
                )
            tri_set.add(tri)

        tet_set: set[tuple[int, int, int, int]] = set()
        for raw_tet in tetrahedra:
            try:
                i, j, k, fourth = raw_tet
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"Each tetrahedron must be a 4-tuple of vertex indices; got {raw_tet!r}."
                ) from exc
            ii = _validate_positive_int(i, "tetrahedron vertex", min_value=0, max_value=n_v - 1)
            ji = _validate_positive_int(j, "tetrahedron vertex", min_value=0, max_value=n_v - 1)
            ki = _validate_positive_int(k, "tetrahedron vertex", min_value=0, max_value=n_v - 1)
            li = _validate_positive_int(
                fourth, "tetrahedron vertex", min_value=0, max_value=n_v - 1
            )
            if len({ii, ji, ki, li}) != 4:
                raise ValidationError(
                    f"Degenerate tetrahedron ({ii}, {ji}, {ki}, {li}) is not a valid 3-simplex."
                )
            tet = tuple(sorted((ii, ji, ki, li)))
            a, b, c, d = tet
            if (
                (b, c, d) not in tri_set
                or (a, c, d) not in tri_set
                or (a, b, d) not in tri_set
                or (a, b, c) not in tri_set
            ):
                raise ValidationError(
                    f"Simplicial closure violated: tetrahedron {tet} requires triangles "
                    f"{(b, c, d)}, {(a, c, d)}, {(a, b, d)}, {(a, b, c)}."
                )
            tet_set.add(tet)

        self._init_validated(
            n_v=n_v,
            edges=tuple(sorted(edge_set)),
            triangles=tuple(sorted(tri_set)),
            tetrahedra=tuple(sorted(tet_set)),
            radius=radius,
        )

    def _init_validated(
        self,
        *,
        n_v: int,
        edges: tuple[tuple[int, int], ...],
        triangles: tuple[tuple[int, int, int], ...],
        tetrahedra: tuple[tuple[int, int, int, int], ...],
        radius: float | None,
    ) -> None:
        self._num_vertices: int = n_v
        self._vertices: tuple[tuple[int], ...] = tuple((idx,) for idx in range(n_v))
        self._edges: tuple[tuple[int, int], ...] = edges
        self._triangles: tuple[tuple[int, int, int], ...] = triangles
        self._tetrahedra: tuple[tuple[int, int, int, int], ...] = tetrahedra
        self._radius: float | None = radius
        self._boundary_1_cache: np.ndarray | None = None
        self._boundary_2_cache: np.ndarray | None = None
        self._boundary_3_cache: np.ndarray | None = None
        self._boundary_sparse_cache: dict[int, Any] = {}
        self._lock = threading.RLock()

    @classmethod
    def _from_validated_simplices(
        cls,
        *,
        num_vertices: int,
        edges: tuple[tuple[int, int], ...],
        triangles: tuple[tuple[int, int, int], ...],
        tetrahedra: tuple[tuple[int, int, int, int], ...],
        radius: float | None = None,
    ) -> SimplicialComplex:
        obj = cls.__new__(cls)
        obj._init_validated(
            n_v=num_vertices,
            edges=edges,
            triangles=triangles,
            tetrahedra=tetrahedra,
            radius=radius,
        )
        return obj

    @classmethod
    def _from_distance_matrix(
        cls,
        dist: np.ndarray,
        radius: float,
        *,
        tol: float = 0.0,
    ) -> SimplicialComplex:
        """Build a Vietoris-Rips simplicial complex from a precomputed symmetric distance matrix."""
        n = dist.shape[0]
        thresh = radius + tol
        if n < 2:
            return cls._from_validated_simplices(
                num_vertices=n,
                edges=(),
                triangles=(),
                tetrahedra=(),
                radius=radius,
            )

        edge_u, edge_v = np.nonzero(np.triu(dist <= thresh, k=1))
        if edge_u.size == 0:
            return cls._from_validated_simplices(
                num_vertices=n,
                edges=(),
                triangles=(),
                tetrahedra=(),
                radius=radius,
            )

        edges_list = list(zip(edge_u.tolist(), edge_v.tolist(), strict=False))
        adj_bits = [0] * n
        for u, v in edges_list:
            adj_bits[u] |= 1 << v

        triangles_list: list[tuple[int, int, int]] = []
        tetrahedra_list: list[tuple[int, int, int, int]] = []
        for i, j in edges_list:
            common_ij = adj_bits[i] & adj_bits[j]
            rem = common_ij
            while rem:
                lsb = rem & -rem
                k = lsb.bit_length() - 1
                triangles_list.append((i, j, k))
                rem ^= lsb
                common_ijk = common_ij & adj_bits[k]
                while common_ijk:
                    lsb4 = common_ijk & -common_ijk
                    tetrahedra_list.append((i, j, k, lsb4.bit_length() - 1))
                    common_ijk ^= lsb4

        return cls._from_validated_simplices(
            num_vertices=n,
            edges=tuple(edges_list),
            triangles=tuple(triangles_list),
            tetrahedra=tuple(tetrahedra_list),
            radius=radius,
        )

    @classmethod
    def from_point_cloud(
        cls,
        points: Any,
        radius: float,
        *,
        tol: float = 0.0,
    ) -> SimplicialComplex:
        """Build a Vietoris-Rips simplicial complex up to 3-simplices at the given radius."""
        pts = _validate_point_cloud(points, "points")
        r = _validate_finite_float(radius, "radius", min_value=0.0)
        eps = _validate_finite_float(tol, "tol", min_value=0.0)
        dist = _pairwise_euclidean_distances(pts)
        return cls._from_distance_matrix(dist, r, tol=eps)

    @property
    def num_vertices(self) -> int:
        return self._num_vertices

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    @property
    def num_triangles(self) -> int:
        return len(self._triangles)

    @property
    def num_tetrahedra(self) -> int:
        return len(self._tetrahedra)

    @property
    def vertices(self) -> tuple[tuple[int], ...]:
        return self._vertices

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return self._edges

    @property
    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        return self._triangles

    @property
    def tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        return self._tetrahedra

    @property
    def radius(self) -> float | None:
        return self._radius

    @property
    def f_vector(self) -> tuple[int, ...]:
        if self._tetrahedra:
            return (
                self._num_vertices,
                len(self._edges),
                len(self._triangles),
                len(self._tetrahedra),
            )
        return (self._num_vertices, len(self._edges), len(self._triangles))

    @property
    def euler_characteristic(self) -> int:
        return self._num_vertices - len(self._edges) + len(self._triangles) - len(self._tetrahedra)

    def simplex_count(self, k: int) -> int:
        order = _validate_positive_int(k, "k", min_value=0, max_value=3)
        counts = (
            self._num_vertices,
            len(self._edges),
            len(self._triangles),
            len(self._tetrahedra),
        )
        return counts[order]

    def _boundary_sparse_ref(self, order: int) -> Any:
        with self._lock:
            cached = self._boundary_sparse_cache.get(order)
            if cached is not None:
                return cached
            sp = _get_scipy_sparse()
            if order == 1:
                n0 = self._num_vertices
                n1 = len(self._edges)
                if n1 == 0:
                    mat = sp.csc_matrix((n0, 0), dtype=np.float64)
                else:
                    edges_arr = np.asarray(self._edges, dtype=np.intp)
                    indices = edges_arr.ravel()
                    data = np.empty(2 * n1, dtype=np.float64)
                    data[0::2] = -1.0
                    data[1::2] = 1.0
                    indptr = np.arange(0, 2 * n1 + 1, 2, dtype=np.intp)
                    mat = sp.csc_matrix((data, indices, indptr), shape=(n0, n1))
                    mat.has_sorted_indices = True
            elif order == 2:
                n1 = len(self._edges)
                n2 = len(self._triangles)
                if n2 == 0:
                    mat = sp.csc_matrix((n1, 0), dtype=np.float64)
                else:
                    n_v = np.int64(self._num_vertices)
                    edges_arr = np.asarray(self._edges, dtype=np.int64)
                    tris_arr = np.asarray(self._triangles, dtype=np.int64)
                    edge_keys = edges_arr[:, 0] * n_v + edges_arr[:, 1]
                    face_keys = np.empty((n2, 3), dtype=np.int64)
                    face_keys[:, 0] = tris_arr[:, 0] * n_v + tris_arr[:, 1]
                    face_keys[:, 1] = tris_arr[:, 0] * n_v + tris_arr[:, 2]
                    face_keys[:, 2] = tris_arr[:, 1] * n_v + tris_arr[:, 2]
                    indices = np.searchsorted(edge_keys, face_keys.ravel()).astype(np.intp)
                    data = np.empty(3 * n2, dtype=np.float64)
                    data[0::3] = 1.0
                    data[1::3] = -1.0
                    data[2::3] = 1.0
                    indptr = np.arange(0, 3 * n2 + 1, 3, dtype=np.intp)
                    mat = sp.csc_matrix((data, indices, indptr), shape=(n1, n2))
                    mat.has_sorted_indices = True
            else:
                n2 = len(self._triangles)
                n3 = len(self._tetrahedra)
                if n3 == 0:
                    mat = sp.csc_matrix((n2, 0), dtype=np.float64)
                elif self._num_vertices <= 2_000_000:
                    n_v = np.int64(self._num_vertices)
                    tris_arr = np.asarray(self._triangles, dtype=np.int64)
                    tets_arr = np.asarray(self._tetrahedra, dtype=np.int64)
                    tri_keys = (tris_arr[:, 0] * n_v + tris_arr[:, 1]) * n_v + tris_arr[:, 2]
                    face_keys = np.empty((n3, 4), dtype=np.int64)
                    face_keys[:, 0] = (tets_arr[:, 0] * n_v + tets_arr[:, 1]) * n_v + tets_arr[:, 2]
                    face_keys[:, 1] = (tets_arr[:, 0] * n_v + tets_arr[:, 1]) * n_v + tets_arr[:, 3]
                    face_keys[:, 2] = (tets_arr[:, 0] * n_v + tets_arr[:, 2]) * n_v + tets_arr[:, 3]
                    face_keys[:, 3] = (tets_arr[:, 1] * n_v + tets_arr[:, 2]) * n_v + tets_arr[:, 3]
                    indices = np.searchsorted(tri_keys, face_keys.ravel()).astype(np.intp)
                    data = np.empty(4 * n3, dtype=np.float64)
                    data[0::4] = -1.0
                    data[1::4] = 1.0
                    data[2::4] = -1.0
                    data[3::4] = 1.0
                    indptr = np.arange(0, 4 * n3 + 1, 4, dtype=np.intp)
                    mat = sp.csc_matrix((data, indices, indptr), shape=(n2, n3))
                    mat.has_sorted_indices = True
                else:
                    tri_index = {tri: idx for idx, tri in enumerate(self._triangles)}
                    indices = np.empty(4 * n3, dtype=np.intp)
                    for col, (i, j, k, fourth) in enumerate(self._tetrahedra):
                        base = 4 * col
                        indices[base] = tri_index[(i, j, k)]
                        indices[base + 1] = tri_index[(i, j, fourth)]
                        indices[base + 2] = tri_index[(i, k, fourth)]
                        indices[base + 3] = tri_index[(j, k, fourth)]
                    data = np.empty(4 * n3, dtype=np.float64)
                    data[0::4] = -1.0
                    data[1::4] = 1.0
                    data[2::4] = -1.0
                    data[3::4] = 1.0
                    indptr = np.arange(0, 4 * n3 + 1, 4, dtype=np.intp)
                    mat = sp.csc_matrix((data, indices, indptr), shape=(n2, n3))
                    mat.has_sorted_indices = True
            self._boundary_sparse_cache[order] = mat
            return mat

    @property
    def boundary_1_sparse(self) -> Any:
        """Sparse CSC boundary operator d_1: C_1 -> C_0."""
        return self._boundary_sparse_ref(1).copy()

    @property
    def boundary_2_sparse(self) -> Any:
        """Sparse CSC boundary operator d_2: C_2 -> C_1."""
        return self._boundary_sparse_ref(2).copy()

    @property
    def boundary_3_sparse(self) -> Any:
        """Sparse CSC boundary operator d_3: C_3 -> C_2."""
        return self._boundary_sparse_ref(3).copy()

    def boundary_operator_sparse(self, k: int) -> Any:
        """Return the sparse CSC k-th boundary operator d_k for k in {1, 2, 3}."""
        order = _validate_positive_int(k, "k", min_value=1, max_value=3)
        return self._boundary_sparse_ref(order).copy()

    @property
    def boundary_1(self) -> np.ndarray:
        """Exact boundary operator d_1: C_1 -> C_0 with d_1([i, j]) = [j] - [i]."""
        with self._lock:
            if self._boundary_1_cache is None:
                self._boundary_1_cache = self._boundary_sparse_ref(1).toarray()
            return self._boundary_1_cache.copy()

    @property
    def boundary_2(self) -> np.ndarray:
        "Exact boundary operator d_2: C_2 -> C_1 with d_2([i, j, k]) = [j, k] - [i, k] + [i, j]."
        with self._lock:
            if self._boundary_2_cache is None:
                self._boundary_2_cache = self._boundary_sparse_ref(2).toarray()
            return self._boundary_2_cache.copy()

    @property
    def boundary_3(self) -> np.ndarray:
        """Return the alternating sum of the four oriented faces of each tetrahedron."""
        with self._lock:
            if self._boundary_3_cache is None:
                self._boundary_3_cache = self._boundary_sparse_ref(3).toarray()
            return self._boundary_3_cache.copy()

    def boundary_operator(self, k: int) -> np.ndarray:
        """Return the k-th boundary operator d_k for k in {1, 2, 3}."""
        order = _validate_positive_int(k, "k", min_value=1, max_value=3)
        if order == 1:
            return self.boundary_1
        if order == 2:
            return self.boundary_2
        return self.boundary_3

    def chain_complex_residual(self) -> float:
        """Return max Frobenius norm of ||d_1 @ d_2||_F and ||d_2 @ d_3||_F."""
        res = 0.0
        if len(self._edges) > 0 and len(self._triangles) > 0:
            prod12 = self._boundary_sparse_ref(1) @ self._boundary_sparse_ref(2)
            if prod12.nnz > 0:
                res = max(res, float(np.linalg.norm(prod12.data)))
        if len(self._triangles) > 0 and len(self._tetrahedra) > 0:
            prod23 = self._boundary_sparse_ref(2) @ self._boundary_sparse_ref(3)
            if prod23.nnz > 0:
                res = max(res, float(np.linalg.norm(prod23.data)))
        return res

    def verify_chain_complex(self, atol: float = 1e-12) -> bool:
        """Return True iff ||d_1 @ d_2||_F <= atol."""
        tol = _validate_finite_float(atol, "atol", min_value=0.0)
        return self.chain_complex_residual() <= tol


class QuantumHodgeLaplacian:
    """Combinatorial Hodge Laplacian spectral engine with native OpenQML quantum evolution."""

    def __init__(self, simplicial_complex: SimplicialComplex) -> None:
        if not isinstance(simplicial_complex, SimplicialComplex):
            raise ValidationError(
                f"simplicial_complex must be a SimplicialComplex instance; got "
                f"{type(simplicial_complex).__name__}."
            )
        self._complex = simplicial_complex
        self._sparse_laplacians: dict[int, Any] = {}
        self._dense_laplacians: dict[int, np.ndarray] = {}
        self._evals_cache: dict[int, np.ndarray] = {}
        self._eig_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._rank_cache: dict[int, int] = {}
        self._lock = threading.RLock()

    @property
    def simplicial_complex(self) -> SimplicialComplex:
        return self._complex

    def _laplacian_dim(self, order: int) -> int:
        if order == 0:
            return self._complex.num_vertices
        if order == 1:
            return self._complex.num_edges
        return self._complex.num_triangles

    def _sparse_laplacian_ref(self, order: int) -> Any:
        with self._lock:
            cached = self._sparse_laplacians.get(order)
            if cached is not None:
                return cached
            sp = _get_scipy_sparse()
            if order == 0:
                b1 = self._complex._boundary_sparse_ref(1)
                mat = (b1 @ b1.T).tocsr()
            elif order == 1:
                if self._complex.num_edges == 0:
                    mat = sp.csr_matrix((0, 0), dtype=np.float64)
                else:
                    b1 = self._complex._boundary_sparse_ref(1)
                    mat = b1.T @ b1
                    if self._complex.num_triangles > 0:
                        b2 = self._complex._boundary_sparse_ref(2)
                        mat = mat + (b2 @ b2.T)
                    mat = mat.tocsr()
            else:
                if self._complex.num_triangles == 0:
                    mat = sp.csr_matrix((0, 0), dtype=np.float64)
                else:
                    b2 = self._complex._boundary_sparse_ref(2)
                    mat = b2.T @ b2
                    if self._complex.num_tetrahedra > 0:
                        b3 = self._complex._boundary_sparse_ref(3)
                        mat = mat + (b3 @ b3.T)
                    mat = mat.tocsr()
            self._sparse_laplacians[order] = mat
            return mat

    def _dense_laplacian_ref(self, order: int) -> np.ndarray:
        with self._lock:
            cached = self._dense_laplacians.get(order)
            if cached is not None:
                return cached
            mat = self._sparse_laplacian_ref(order).toarray()
            if mat.shape[0] > 0:
                mat = 0.5 * (mat + mat.T)
            self._dense_laplacians[order] = mat
            return mat

    def _boundary_rank(self, order: int) -> int:
        with self._lock:
            cached = self._rank_cache.get(order)
            if cached is not None:
                return cached
            if order == 1:
                n0 = self._complex.num_vertices
                if self._complex.num_edges == 0:
                    rank = 0
                else:
                    l0 = self._sparse_laplacian_ref(0)
                    n_comp = int(
                        _get_scipy_csgraph().connected_components(
                            l0, directed=False, return_labels=False
                        )
                    )
                    rank = n0 - n_comp
            elif order == 2:
                b2 = self._complex._boundary_sparse_ref(2)
                rank = _sparse_integer_rank(b2)
            else:
                b3 = self._complex._boundary_sparse_ref(3)
                rank = _sparse_integer_rank(b3)
            self._rank_cache[order] = rank
            return rank

    @property
    def delta_0(self) -> np.ndarray:
        """0-th combinatorial Hodge Laplacian Delta_0 = d_1 d_1^T."""
        return self._dense_laplacian_ref(0).copy()

    @property
    def delta_1(self) -> np.ndarray:
        """1-st combinatorial Hodge Laplacian Delta_1 = d_1^T d_1 + d_2 d_2^T."""
        return self._dense_laplacian_ref(1).copy()

    @property
    def delta_2(self) -> np.ndarray:
        """2-nd combinatorial Hodge Laplacian Delta_2 = d_2^T d_2 + d_3 d_3^T."""
        return self._dense_laplacian_ref(2).copy()

    def laplacian(self, order: int) -> np.ndarray:
        """Return the k-th combinatorial Hodge Laplacian Delta_k for k in {0, 1, 2}."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        return self._dense_laplacian_ref(k).copy()

    def laplacian_sparse(self, order: int) -> Any:
        """Return the sparse CSR k-th combinatorial Hodge Laplacian Delta_k for k in {0, 1, 2}."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        return self._sparse_laplacian_ref(k).copy()

    def _raw_eigenvalues(self, order: int) -> np.ndarray:
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        with self._lock:
            cached = self._evals_cache.get(k)
            if cached is not None:
                return cached
            if k in self._eig_cache:
                evals = self._eig_cache[k][0]
                self._evals_cache[k] = evals
                return evals

            dim = self._laplacian_dim(k)
            if dim == 0:
                evals = np.zeros((0,), dtype=np.float64)
                self._evals_cache[k] = evals
                return evals

            if k == 1:
                n0 = self._complex.num_vertices
                n1 = self._complex.num_edges
                n2 = self._complex.num_triangles
                if n2 == 0 and (0 in self._evals_cache or n0 < n1):
                    evals0 = self._raw_eigenvalues(0)
                    rank1 = self._boundary_rank(1)
                    pos_down = (
                        evals0[n0 - rank1 :] if rank1 > 0 else np.zeros((0,), dtype=np.float64)
                    )
                    n_zeros = n1 - pos_down.shape[0]
                    if n_zeros >= 0:
                        evals = np.concatenate([np.zeros(n_zeros, dtype=np.float64), pos_down])
                        self._evals_cache[k] = evals
                        return evals
                elif 0 < n2 < int(0.75 * n1) and n1 > 64:
                    evals0 = self._raw_eigenvalues(0)
                    rank1 = self._boundary_rank(1)
                    pos_down = (
                        evals0[n0 - rank1 :] if rank1 > 0 else np.zeros((0,), dtype=np.float64)
                    )
                    b2 = self._complex._boundary_sparse_ref(2)
                    up_gram = (b2.T @ b2).toarray()
                    ev_up = np.linalg.eigvalsh(up_gram)
                    pos_up = ev_up[ev_up > 1e-11]
                    n_zeros = n1 - pos_down.shape[0] - pos_up.shape[0]
                    if n_zeros >= 0:
                        evals = np.concatenate(
                            [np.zeros(n_zeros, dtype=np.float64), pos_down, pos_up]
                        )
                        evals.sort()
                        self._evals_cache[k] = evals
                        return evals
            elif k == 2:
                n1 = self._complex.num_edges
                n2 = self._complex.num_triangles
                n3 = self._complex.num_tetrahedra
                if n3 == 0 and n1 < int(0.75 * n2) and n2 > 64:
                    b2 = self._complex._boundary_sparse_ref(2)
                    down_gram = (b2 @ b2.T).toarray()
                    ev_down = np.linalg.eigvalsh(down_gram)
                    pos_down = ev_down[ev_down > 1e-11]
                    n_zeros = n2 - pos_down.shape[0]
                    if n_zeros >= 0:
                        evals = np.concatenate([np.zeros(n_zeros, dtype=np.float64), pos_down])
                        self._evals_cache[k] = evals
                        return evals

            mat = self._dense_laplacian_ref(k)
            evals = np.linalg.eigvalsh(mat)
            self._evals_cache[k] = evals
            return evals

    def _raw_eigendecomposition(self, order: int) -> tuple[np.ndarray, np.ndarray]:
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        with self._lock:
            if k not in self._eig_cache:
                dim = self._laplacian_dim(k)
                if dim == 0:
                    evals = np.zeros((0,), dtype=np.float64)
                    evecs = np.zeros((0, 0), dtype=np.float64)
                    self._eig_cache[k] = (evals, evecs)
                    self._evals_cache[k] = evals
                else:
                    mat = self._dense_laplacian_ref(k)
                    evals, evecs = np.linalg.eigh(mat)
                    self._eig_cache[k] = (evals, evecs)
                    self._evals_cache[k] = evals
            return self._eig_cache[k]

    def is_symmetric_psd(self, order: int, tol: float = 1e-10) -> bool:
        """Check symmetry and positive semi-definiteness of Delta_k within tol."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        eps = _validate_finite_float(tol, "tol", min_value=0.0)
        mat = self._sparse_laplacian_ref(k)
        if mat.shape[0] == 0:
            return True
        diff = mat - mat.T
        if diff.nnz > 0 and float(np.max(np.abs(diff.data))) > eps:
            return False
        evals = self._raw_eigenvalues(k)
        return bool(np.min(evals) >= -eps)

    def eigenvalues(self, order: int) -> np.ndarray:
        """Return sorted non-negative eigenvalues of Delta_k."""
        evals = self._raw_eigenvalues(order)
        if evals.shape[0] == 0:
            return evals.copy()
        return np.maximum(evals, 0.0)

    def eigendecomposition(self, order: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (eigenvalues, eigenvectors) of Delta_k with non-negative clamped spectrum."""
        evals, evecs = self._raw_eigendecomposition(order)
        return np.maximum(evals, 0.0), evecs.copy()

    def betti_number(self, order: int, tol: float = 1e-9) -> int:
        """Return the k-th Betti number beta_k = dim ker(Delta_k)."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        eps = _validate_finite_float(tol, "tol", strictly_positive=True)
        dim = self._laplacian_dim(k)
        if dim == 0:
            return 0

        if k in self._evals_cache:
            return int(np.sum(np.abs(self._evals_cache[k]) <= eps))

        if k == 0 and eps < 2.0 / max(1, dim * dim):
            return dim - self._boundary_rank(1)

        if k == 1 and self._complex.num_triangles == 0:
            n0 = self._complex.num_vertices
            if eps < 2.0 / max(1, n0 * n0):
                return dim - self._boundary_rank(1)

        if dim >= _LARGE_SPARSE_BETTI_DIM and eps <= 1e-6:
            if k == 1:
                return dim - self._boundary_rank(1) - self._boundary_rank(2)
            return dim - self._boundary_rank(2) - self._boundary_rank(3)

        evals = self._raw_eigenvalues(k)
        return int(np.sum(np.abs(evals) <= eps))

    def betti_numbers(self, tol: float = 1e-9) -> tuple[int, int]:
        """Return (beta_0, beta_1) for the simplicial complex."""
        return (self.betti_number(0, tol=tol), self.betti_number(1, tol=tol))

    def harmonic_subspace(self, order: int, tol: float = 1e-9) -> np.ndarray:
        """Return orthonormal basis vectors spanning ker(Delta_k) (harmonic k-forms)."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        eps = _validate_finite_float(tol, "tol", strictly_positive=True)
        evals, evecs = self._raw_eigendecomposition(k)
        if evals.shape[0] == 0:
            return np.zeros((0, 0), dtype=np.float64)
        mask = np.abs(evals) <= eps
        return evecs[:, mask].copy()

    def spectral_gap(self, order: int, tol: float = 1e-9) -> float:
        """Return the smallest strictly positive eigenvalue of Delta_k (or 0.0 if none)."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        eps = _validate_finite_float(tol, "tol", strictly_positive=True)
        dim = self._laplacian_dim(k)
        if dim == 0:
            return 0.0

        if k not in self._evals_cache and dim >= _LARGE_SPARSE_GAP_DIM and eps <= 1e-6:
            beta_k = self.betti_number(k, tol=eps)
            if beta_k >= dim:
                return 0.0
            k_req = beta_k + 1
            if k_req + 2 < dim // 4:
                l_sp = self._sparse_laplacian_ref(k)
                eigsh = _get_scipy_splinalg().eigsh
                try:
                    vals = eigsh(
                        l_sp,
                        k=k_req,
                        sigma=-1e-2,
                        which="LM",
                        return_eigenvectors=False,
                    )
                    vals = np.sort(np.maximum(vals, 0.0))
                    pos = vals[vals > eps]
                    if pos.size > 0:
                        return float(pos[0])
                except (np.linalg.LinAlgError, RuntimeError):
                    pass

        evals = self.eigenvalues(k)
        pos = evals[evals > eps]
        return float(pos[0]) if pos.size > 0 else 0.0

    def heat_kernel_trace(self, order: int, t: float) -> float:
        """Compute the heat-kernel trace Tr(exp(-t * Delta_k)) for diffusion time t >= 0."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        time = _validate_finite_float(t, "t", min_value=0.0)
        evals = self.eigenvalues(k)
        if evals.shape[0] == 0:
            return 0.0
        with np.errstate(over="ignore"):
            return float(np.sum(np.exp(-time * evals)))

    def heat_kernel_density_matrix(self, order: int, t: float) -> np.ndarray:
        """Compute normalized quantum thermal density matrix rho_k(t) = exp(-t Delta_k) / Z_k(t)."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        time = _validate_finite_float(t, "t", min_value=0.0)
        evals, evecs = self.eigendecomposition(k)
        if evals.shape[0] == 0:
            return np.zeros((0, 0), dtype=np.float64)
        rel_evals = evals - float(evals[0])
        with np.errstate(over="ignore"):
            shifted = -time * rel_evals
        weights = np.exp(shifted)
        probs = weights / float(np.sum(weights))
        rho = (evecs * probs[np.newaxis, :]) @ evecs.T
        rho = 0.5 * (rho + rho.T)
        return rho

    def spectral_entropy(self, order: int, t: float, *, base: float = math.e) -> float:
        """Compute von Neumann entropy S(rho_k(t)) = -Tr(rho_k(t) log rho_k(t))."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        time = _validate_finite_float(t, "t", min_value=0.0)
        log_base = _validate_finite_float(base, "base", strictly_positive=True)
        if log_base <= 1.0 + 1e-12:
            raise ValidationError(f"base must be strictly greater than 1.0; got {log_base}.")
        evals = self.eigenvalues(k)
        if evals.shape[0] == 0:
            return 0.0
        rel_evals = evals - float(evals[0])
        with np.errstate(over="ignore"):
            shifted = -time * rel_evals
        weights = np.exp(shifted)
        z = float(np.sum(weights))
        log_z = math.log(z)
        probs = weights / z
        log_p = shifted - log_z
        nz = (probs > 0.0) & np.isfinite(log_p)
        entropy_nats = float(-np.sum(probs[nz] * log_p[nz]))
        entropy = entropy_nats / math.log(log_base)
        return max(0.0, entropy)

    def evolution_operator(
        self,
        order: int,
        time: float,
        *,
        pad_to_power_of_two: bool = True,
    ) -> np.ndarray:
        """Construct the unitary quantum evolution operator U_k(t) = exp(-i * t * Delta_k)."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        t_val = _validate_finite_float(time, "time")
        evals, evecs = self.eigendecomposition(k)
        dim = evals.shape[0]
        if dim == 0:
            if not pad_to_power_of_two:
                return np.zeros((0, 0), dtype=np.complex128)
            return np.eye(2, dtype=np.complex128)

        if t_val == 0.0:
            angles = np.zeros_like(evals, dtype=np.float64)
        else:
            max_ev = float(np.max(np.abs(evals)))
            if abs(t_val) <= 1e150 / max(1.0, max_ev):
                angles = t_val * evals
            else:
                two_pi = 2.0 * math.pi
                angles = np.empty_like(evals, dtype=np.float64)
                for idx, ev in enumerate(evals):
                    ev_f = float(ev)
                    if ev_f == 0.0:
                        angles[idx] = 0.0
                    elif abs(t_val) > 1e150 / max(1.0, abs(ev_f)):
                        period = two_pi / ev_f
                        angles[idx] = math.fmod(t_val, period) * ev_f
                    else:
                        angles[idx] = t_val * ev_f
        phases = np.exp(-1j * angles)
        u_sub = (evecs * phases[np.newaxis, :]) @ evecs.T.conj()
        if not pad_to_power_of_two:
            return u_sub

        num_qubits = max(1, int(math.ceil(math.log2(dim))))
        full_dim = 1 << num_qubits
        u_full = np.eye(full_dim, dtype=np.complex128)
        u_full[:dim, :dim] = u_sub
        return u_full

    @staticmethod
    def _prepare_initial_state(
        initial_state: Any,
        dim: int,
        full_dim: int,
    ) -> np.ndarray:
        raw_in = np.asarray(initial_state)
        if raw_in.dtype == np.bool_:
            raise ValidationError("initial_state must be numeric, not boolean.")
        try:
            raw = np.asarray(raw_in, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "initial_state must be convertible to a 1D complex vector."
            ) from exc
        if raw.ndim != 1 or raw.shape[0] not in (dim, full_dim):
            raise ValidationError(
                f"initial_state must be a 1D vector of length {dim} or {full_dim}; "
                f"got shape {raw.shape}."
            )
        if not np.all(np.isfinite(raw)):
            raise ValidationError("initial_state contains NaN or Inf values.")
        max_abs = float(np.max(np.abs(raw)))
        if max_abs <= 0.0:
            raise ValidationError("initial_state must have strictly positive finite norm.")
        scaled = raw / max_abs
        norm = float(np.linalg.norm(scaled))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValidationError("initial_state must have strictly positive finite norm.")
        padded = np.zeros(full_dim, dtype=np.complex128)
        padded[: raw.shape[0]] = scaled / norm
        return padded

    def build_quantum_evolution_circuit(
        self,
        order: int,
        time: float,
        *,
        initial_state: np.ndarray | None = None,
        max_qubits: int | None = None,
        max_memory_mb: float | None = None,
    ) -> Circuit:
        """Encode exp(-i * t * Delta_k) as a native OpenQML quantum Circuit."""
        from ..compute.kernel import check_qubit_memory_budget

        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        t_val = _validate_finite_float(time, "time")
        q_limit = (
            None
            if max_qubits is None
            else _validate_positive_int(max_qubits, "max_qubits", min_value=1)
        )

        dim = self._laplacian_dim(k)
        if dim == 0:
            raise ValidationError(
                f"Cannot build quantum evolution circuit for empty order-{k} Hodge Laplacian."
            )
        num_qubits = max(1, int(math.ceil(math.log2(dim))))
        check_qubit_memory_budget(
            num_qubits,
            exponent_scale=2,
            itemsize=16,
            copies=2,
            max_memory_mb=max_memory_mb,
            max_qubits=q_limit,
            label=f"Order-{k} Hodge Laplacian unitary",
        )

        full_dim = 1 << num_qubits
        qubits = tuple(range(num_qubits))
        circuit = Circuit(num_qubits)

        if initial_state is not None:
            padded = self._prepare_initial_state(initial_state, dim, full_dim)
            u_prep = _householder_state_prep_unitary(padded)
            circuit = circuit.unitary(u_prep, *qubits)

        u_evol = self.evolution_operator(k, t_val, pad_to_power_of_two=True)
        circuit = circuit.unitary(u_evol, *qubits)
        return circuit

    def simulate_quantum_evolution(
        self,
        order: int,
        time: float,
        *,
        initial_state: np.ndarray | None = None,
        max_qubits: int | None = None,
    ) -> np.ndarray:
        """Simulate exp(-i * t * Delta_k) |psi_0> using OpenQML's native statevector simulator."""
        circuit = self.build_quantum_evolution_circuit(
            order,
            time,
            initial_state=initial_state,
            max_qubits=max_qubits,
        )
        return np.asarray(statevector(circuit), dtype=np.complex128)

    def quantum_loschmidt_echo(
        self,
        order: int,
        time: float,
        *,
        initial_state: np.ndarray | None = None,
        max_qubits: int | None = None,
    ) -> float:
        """Compute survival probability |<psi_0 | exp(-i * t * Delta_k) | psi_0>|^2 via OpenQML."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        dim = self._laplacian_dim(k)
        if dim == 0:
            raise ValidationError(
                f"Cannot compute quantum Loschmidt echo for empty order-{k} Hodge Laplacian."
            )
        num_qubits = max(1, int(math.ceil(math.log2(dim))))
        full_dim = 1 << num_qubits

        if initial_state is None:
            psi0 = np.zeros(full_dim, dtype=np.complex128)
            psi0[0] = 1.0
        else:
            psi0 = self._prepare_initial_state(initial_state, dim, full_dim)

        evolved = self.simulate_quantum_evolution(
            k,
            time,
            initial_state=None if initial_state is None else psi0,
            max_qubits=max_qubits,
        )
        overlap = np.vdot(psi0, evolved)
        return float(min(1.0, max(0.0, abs(overlap) ** 2)))


@dataclass(frozen=True)
class PersistentTopologyReport:
    """Immutable multi-scale persistent Betti and quantum heat-kernel filtration report."""

    radii: np.ndarray
    diffusion_times: np.ndarray
    betti_0_curve: np.ndarray
    betti_1_curve: np.ndarray
    heat_trace_0: np.ndarray
    heat_trace_1: np.ndarray
    spectral_entropy_0: np.ndarray
    spectral_entropy_1: np.ndarray
    euler_characteristic_curve: np.ndarray
    spectral_gap_0: np.ndarray
    spectral_gap_1: np.ndarray
    fingerprint: np.ndarray
    max_chain_complex_residual: float
    num_vertices: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "radii": self.radii.tolist(),
            "diffusion_times": self.diffusion_times.tolist(),
            "betti_0_curve": self.betti_0_curve.tolist(),
            "betti_1_curve": self.betti_1_curve.tolist(),
            "heat_trace_0": self.heat_trace_0.tolist(),
            "heat_trace_1": self.heat_trace_1.tolist(),
            "spectral_entropy_0": self.spectral_entropy_0.tolist(),
            "spectral_entropy_1": self.spectral_entropy_1.tolist(),
            "euler_characteristic_curve": self.euler_characteristic_curve.tolist(),
            "spectral_gap_0": self.spectral_gap_0.tolist(),
            "spectral_gap_1": self.spectral_gap_1.tolist(),
            "fingerprint": self.fingerprint.tolist(),
            "max_chain_complex_residual": float(self.max_chain_complex_residual),
            "num_vertices": int(self.num_vertices),
        }


def _vectorized_heat_and_entropy(
    evals: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute heat-kernel traces and von Neumann spectral entropies across diffusion times."""
    n_t = times.shape[0]
    if evals.shape[0] == 0:
        zeros = np.zeros(n_t, dtype=np.float64)
        return zeros, zeros.copy()
    with np.errstate(over="ignore"):
        heat = np.sum(np.exp(-times[:, np.newaxis] * evals[np.newaxis, :]), axis=1)
        rel = evals - float(evals[0])
        shifted = -times[:, np.newaxis] * rel[np.newaxis, :]
    weights = np.exp(shifted)
    z = np.sum(weights, axis=1)
    log_z = np.log(z)
    probs = weights / z[:, np.newaxis]
    log_p = shifted - log_z[:, np.newaxis]
    valid = (probs > 0.0) & np.isfinite(log_p)
    safe_log_p = np.where(valid, log_p, 0.0)
    entropy = np.maximum(0.0, -np.sum(probs * safe_log_p, axis=1))
    return heat, entropy


class QuantumTopologicalFeatureExtractor:
    """Multi-scale Vietoris-Rips persistent Betti and quantum heat-kernel feature extractor."""

    def __init__(
        self,
        radii: Sequence[float] | None = None,
        diffusion_times: Sequence[float] = (0.1, 0.5, 1.0, 2.0),
        *,
        capacity: Literal["small", "medium", "large", "expressive"] | None = None,
        tol: float = 1e-9,
        complex_tol: float = 0.0,
        num_auto_radii: int | None = None,
    ) -> None:
        _cap_radii = {"small": 4, "medium": 8, "large": 12, "expressive": 12}
        if capacity is not None and capacity not in _cap_radii:
            raise ValidationError(
                f"capacity must be one of {tuple(_cap_radii.keys())}; got {capacity!r}."
            )
        resolved_auto_radii = (
            num_auto_radii
            if num_auto_radii is not None
            else (_cap_radii[capacity] if capacity is not None else 8)
        )
        self._radii: np.ndarray | None = (
            np.sort(
                _validate_float_sequence(radii, "radii", strictly_positive=False, min_value=0.0)
            )
            if radii is not None
            else None
        )
        self._fitted_radii_: np.ndarray | None = None
        self._diffusion_times: np.ndarray = _validate_float_sequence(
            diffusion_times,
            "diffusion_times",
            strictly_positive=False,
            min_value=0.0,
        )
        self._tol: float = _validate_finite_float(tol, "tol", strictly_positive=True)
        self._complex_tol: float = _validate_finite_float(complex_tol, "complex_tol", min_value=0.0)
        self._num_auto_radii: int = _validate_positive_int(
            resolved_auto_radii, "num_auto_radii", min_value=2
        )
        self._capacity = capacity

    @property
    def radii(self) -> np.ndarray | None:
        return None if self._radii is None else self._radii.copy()

    @property
    def diffusion_times(self) -> np.ndarray:
        return self._diffusion_times.copy()

    def _resolve_radii_from_condensed(
        self,
        condensed: np.ndarray,
        radii: Sequence[float] | None,
    ) -> np.ndarray:
        if radii is not None:
            return np.sort(
                _validate_float_sequence(radii, "radii", strictly_positive=False, min_value=0.0)
            )
        if self._radii is not None:
            return self._radii.copy()
        pos = condensed[condensed > 0.0]
        if pos.size == 0:
            return np.linspace(0.0, 1.0, self._num_auto_radii, dtype=np.float64)
        pos_finite = pos[np.isfinite(pos)]
        max_safe = 0.5 * float(np.finfo(np.float64).max)
        d_max = min(float(np.max(pos_finite)), max_safe) if pos_finite.size > 0 else max_safe
        return np.linspace(0.05 * d_max, 0.95 * d_max, self._num_auto_radii, dtype=np.float64)

    def _resolve_radii(self, points: np.ndarray, radii: Sequence[float] | None) -> np.ndarray:
        if radii is not None:
            return np.sort(
                _validate_float_sequence(radii, "radii", strictly_positive=False, min_value=0.0)
            )
        if self._radii is not None:
            return self._radii.copy()
        condensed = _pairwise_euclidean_pdist(points)
        return self._resolve_radii_from_condensed(condensed, None)

    def extract(
        self,
        points: Any,
        *,
        radii: Sequence[float] | None = None,
    ) -> PersistentTopologyReport:
        """Extract persistent Betti curves and quantum heat-kernel topological fingerprint."""
        pts = _validate_point_cloud(points, "points")
        n = pts.shape[0]
        condensed = _pairwise_euclidean_pdist(pts)
        grid = self._resolve_radii_from_condensed(condensed, radii)
        dist = (
            _get_scipy_distance().squareform(condensed)
            if n >= 2
            else np.zeros((n, n), dtype=np.float64)
        )
        times = self._diffusion_times
        eps = self._tol

        n_r = grid.shape[0]
        n_t = times.shape[0]

        b0_curve = np.zeros(n_r, dtype=np.int64)
        b1_curve = np.zeros(n_r, dtype=np.int64)
        euler_curve = np.zeros(n_r, dtype=np.int64)
        gap0_curve = np.zeros(n_r, dtype=np.float64)
        gap1_curve = np.zeros(n_r, dtype=np.float64)
        heat0 = np.zeros((n_r, n_t), dtype=np.float64)
        heat1 = np.zeros((n_r, n_t), dtype=np.float64)
        ent0 = np.zeros((n_r, n_t), dtype=np.float64)
        ent1 = np.zeros((n_r, n_t), dtype=np.float64)
        max_residual = 0.0
        prev_edge_count = -1

        for i, r in enumerate(grid):
            r_float = float(r)
            thresh = r_float + self._complex_tol
            edge_count = int(np.count_nonzero(condensed <= thresh)) if condensed.size > 0 else 0

            if i > 0 and edge_count == prev_edge_count:
                b0_curve[i] = b0_curve[i - 1]
                b1_curve[i] = b1_curve[i - 1]
                euler_curve[i] = euler_curve[i - 1]
                gap0_curve[i] = gap0_curve[i - 1]
                gap1_curve[i] = gap1_curve[i - 1]
                heat0[i] = heat0[i - 1]
                heat1[i] = heat1[i - 1]
                ent0[i] = ent0[i - 1]
                ent1[i] = ent1[i - 1]
                continue

            prev_edge_count = edge_count
            if edge_count == 0:
                b0_curve[i] = n
                b1_curve[i] = 0
                euler_curve[i] = n
                gap0_curve[i] = 0.0
                gap1_curve[i] = 0.0
                heat0[i] = float(n)
                ent0[i] = math.log(n) if n > 1 else 0.0
                continue

            sc = SimplicialComplex._from_distance_matrix(dist, r_float, tol=self._complex_tol)
            max_residual = max(max_residual, sc.chain_complex_residual())
            hodge = QuantumHodgeLaplacian(sc)

            evals0 = hodge.eigenvalues(0)
            evals1 = hodge.eigenvalues(1)

            b0_curve[i] = int(np.sum(np.abs(evals0) <= eps))
            b1_curve[i] = int(np.sum(np.abs(evals1) <= eps)) if evals1.size > 0 else 0
            euler_curve[i] = sc.euler_characteristic

            pos0 = evals0[evals0 > eps]
            gap0_curve[i] = float(pos0[0]) if pos0.size > 0 else 0.0
            pos1 = evals1[evals1 > eps]
            gap1_curve[i] = float(pos1[0]) if pos1.size > 0 else 0.0

            heat0[i], ent0[i] = _vectorized_heat_and_entropy(evals0, times)
            heat1[i], ent1[i] = _vectorized_heat_and_entropy(evals1, times)

        fingerprint = np.concatenate(
            [
                b0_curve.astype(np.float64),
                b1_curve.astype(np.float64),
                heat0.ravel(),
                heat1.ravel(),
                ent0.ravel(),
                ent1.ravel(),
            ]
        )

        return PersistentTopologyReport(
            radii=grid,
            diffusion_times=times.copy(),
            betti_0_curve=b0_curve,
            betti_1_curve=b1_curve,
            heat_trace_0=heat0,
            heat_trace_1=heat1,
            spectral_entropy_0=ent0,
            spectral_entropy_1=ent1,
            euler_characteristic_curve=euler_curve,
            spectral_gap_0=gap0_curve,
            spectral_gap_1=gap1_curve,
            fingerprint=fingerprint,
            max_chain_complex_residual=max_residual,
            num_vertices=n,
        )

    @staticmethod
    def _is_point_cloud_sequence(data: Any) -> bool:
        """Return True if data is a non-empty list/tuple of 2D point-cloud array-likes."""
        if not isinstance(data, (list, tuple)) or len(data) == 0:
            return False
        first = data[0]
        if isinstance(first, np.ndarray):
            return first.ndim == 2
        if isinstance(first, (list, tuple)):
            try:
                return np.asarray(first).ndim == 2
            except ValueError:
                return False
        return False

    def fit(self, X: Any, y: Any = None) -> QuantumTopologicalFeatureExtractor:
        """Learn a shared multi-scale filtration grid from a point cloud `(N, D)`,
        a 3D batch `(B, N, D)`, or a sequence of variable-size 2D point clouds.
        """
        del y
        if self._is_point_cloud_sequence(X):
            clouds: list[Any] = list(X)
        else:
            try:
                raw = np.asarray(X)
            except ValueError as exc:
                raise ValidationError(
                    "X must be a 2D point cloud (N, D), a 3D batch (B, N, D), "
                    "or a sequence of 2D point clouds."
                ) from exc
            if raw.ndim == 2:
                pts = _validate_point_cloud(raw, "X")
                self._fitted_radii_ = self._resolve_radii(pts, None)
                return self
            if raw.ndim == 3 and raw.shape[0] >= 1:
                clouds = [raw[b] for b in range(raw.shape[0])]
            else:
                raise ValidationError(
                    "X must be a 2D point cloud (N, D) or 3D batch (B, N, D); "
                    f"got shape {raw.shape}."
                )

        max_d = 0.0
        for b, cloud in enumerate(clouds):
            pts_b = _validate_point_cloud(cloud, f"X[{b}]")
            upper = _pairwise_euclidean_pdist(pts_b)
            pos = upper[(upper > 0.0) & np.isfinite(upper)]
            if pos.size > 0:
                max_d = max(max_d, float(np.max(pos)))
        if self._radii is not None:
            self._fitted_radii_ = self._radii.copy()
        elif max_d <= 0.0:
            self._fitted_radii_ = np.linspace(0.0, 1.0, self._num_auto_radii, dtype=np.float64)
        else:
            max_safe = 0.5 * float(np.finfo(np.float64).max)
            d_max = min(max_d, max_safe)
            self._fitted_radii_ = np.linspace(
                0.05 * d_max, 0.95 * d_max, self._num_auto_radii, dtype=np.float64
            )
        return self

    def transform(
        self,
        points: Any,
        *,
        radii: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Return a 1D fingerprint for `(N, D)` or 2D `(B, F)` fingerprints for batches."""
        effective_radii = radii if radii is not None else self._fitted_radii_
        if self._is_point_cloud_sequence(points):
            return np.stack(
                [self.extract(cloud, radii=effective_radii).fingerprint for cloud in points],
                axis=0,
            )
        try:
            raw = np.asarray(points)
        except ValueError as exc:
            raise ValidationError(
                "points must be a 2D point cloud (N, D), a 3D batch (B, N, D), "
                "or a sequence of 2D point clouds."
            ) from exc
        if raw.ndim == 3:
            if raw.shape[0] < 1:
                raise ValidationError(f"points batch must be non-empty; got shape {raw.shape}.")
            return np.stack(
                [
                    self.extract(raw[b], radii=effective_radii).fingerprint
                    for b in range(raw.shape[0])
                ],
                axis=0,
            )
        return self.extract(points, radii=effective_radii).fingerprint

    def fit_transform(
        self,
        X: Any,
        y: Any = None,
        *,
        radii: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Fit the filtration grid on `X` and return topological fingerprint features."""
        self.fit(X, y=y)
        return self.transform(X, radii=radii)

    def verify_rigid_invariance(
        self,
        points: Any,
        rotation: Any,
        translation: Any,
        *,
        radii: Sequence[float] | None = None,
        atol: float = 1e-11,
    ) -> tuple[bool, float]:
        """Verify fingerprint invariance under orthogonal rotation R and translation b."""
        pts = _validate_point_cloud(points, "points")
        dim = pts.shape[1]
        eps = _validate_finite_float(atol, "atol", strictly_positive=True)

        raw_rot = np.asarray(rotation)
        if np.iscomplexobj(raw_rot) or raw_rot.dtype == np.bool_:
            raise ValidationError("rotation must contain real numeric values.")
        try:
            rot = np.asarray(raw_rot, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("rotation must be convertible to a 2D float matrix.") from exc
        if rot.shape != (dim, dim) or not np.all(np.isfinite(rot)):
            raise ValidationError(
                f"rotation must be a finite ({dim}, {dim}) matrix; got shape {rot.shape}."
            )
        orth_err = float(np.max(np.abs(rot.T @ rot - np.eye(dim))))
        if orth_err > 1e-8:
            raise ValidationError(
                f"rotation must be an orthogonal matrix (||R^T R - I||_inf <= 1e-8); "
                f"got {orth_err:.3e}."
            )

        raw_trans = np.asarray(translation)
        if np.iscomplexobj(raw_trans) or raw_trans.dtype == np.bool_:
            raise ValidationError("translation must contain real numeric values.")
        try:
            trans = np.asarray(raw_trans, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("translation must be convertible to a 1D float vector.") from exc
        if trans.shape != (dim,) or not np.all(np.isfinite(trans)):
            raise ValidationError(
                f"translation must be a finite ({dim},) vector; got shape {trans.shape}."
            )

        transformed = pts @ rot.T + trans[np.newaxis, :]
        rep_orig = self.extract(pts, radii=radii)
        rep_trans = self.extract(transformed, radii=radii)
        max_diff = float(np.max(np.abs(rep_orig.fingerprint - rep_trans.fingerprint)))
        return (max_diff < eps, max_diff)
