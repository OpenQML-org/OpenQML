"""Quantum Topological Data Analysis (QTDA) and Combinatorial Hodge Laplacian Engine.

Pure-NumPy and OpenQML IR/Simulator persistent topological feature extraction
and combinatorial Hodge-Laplacian spectral analysis:

- ``SimplicialComplex``: Vietoris-Rips simplicial complexes up to 2-simplices
  (vertices, edges, triangles), oriented boundary operators :math:`\\partial_1, \\partial_2`,
  and chain-complex verification :math:`\\partial_1 \\partial_2 = 0`.
- ``QuantumHodgeLaplacian``: symmetric positive semi-definite combinatorial Hodge
  Laplacians :math:`\\Delta_0, \\Delta_1, \\Delta_2`, Betti numbers :math:`\\beta_0, \\beta_1`,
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


def _pairwise_euclidean_distances(points: np.ndarray) -> np.ndarray:
    """Compute a strictly symmetric pairwise Euclidean distance matrix without cancellation or
    overflow.
    """
    raw_scale = float(np.max(np.abs(points))) if points.size > 0 else 0.0
    if raw_scale == 0.0:
        return np.zeros((points.shape[0], points.shape[0]), dtype=np.float64)
    if raw_scale > 1e100 or raw_scale < 1e-100:
        pts_s = points / raw_scale
        pts_s = pts_s - np.mean(pts_s, axis=0, keepdims=True)
        sub_scale = float(np.max(np.abs(pts_s)))
        if sub_scale == 0.0:
            return np.zeros((points.shape[0], points.shape[0]), dtype=np.float64)
        diff = pts_s[:, np.newaxis, :] - pts_s[np.newaxis, :, :]
        with np.errstate(over="ignore"):
            dist = np.linalg.norm(diff, axis=-1) * raw_scale
            dist = 0.5 * dist + 0.5 * dist.T
    else:
        pts = points - np.mean(points, axis=0, keepdims=True)
        max_abs = float(np.max(np.abs(pts))) if pts.size > 0 else 0.0
        if max_abs == 0.0:
            return np.zeros((points.shape[0], points.shape[0]), dtype=np.float64)
        if max_abs > 1e100 or max_abs < 1e-100:
            pts_s = pts / max_abs
            diff = pts_s[:, np.newaxis, :] - pts_s[np.newaxis, :, :]
            with np.errstate(over="ignore"):
                dist = np.linalg.norm(diff, axis=-1) * max_abs
                dist = 0.5 * dist + 0.5 * dist.T
        else:
            diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            dist = 0.5 * dist + 0.5 * dist.T
    np.fill_diagonal(dist, 0.0)
    return dist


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
    """Oriented abstract simplicial complex up to 2-simplices (vertices, edges, triangles)."""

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

        self._num_vertices: int = n_v
        self._vertices: tuple[tuple[int], ...] = tuple((idx,) for idx in range(n_v))
        self._edges: tuple[tuple[int, int], ...] = tuple(sorted(edge_set))
        self._triangles: tuple[tuple[int, int, int], ...] = tuple(sorted(tri_set))
        self._tetrahedra: tuple[tuple[int, int, int, int], ...] = tuple(sorted(tet_set))
        self._radius: float | None = radius
        self._boundary_1_cache: np.ndarray | None = None
        self._boundary_2_cache: np.ndarray | None = None
        self._boundary_3_cache: np.ndarray | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_point_cloud(
        cls,
        points: Any,
        radius: float,
        *,
        tol: float = 0.0,
    ) -> SimplicialComplex:
        """Build a Vietoris-Rips simplicial complex up to 2-simplices at the given radius."""
        pts = _validate_point_cloud(points, "points")
        r = _validate_finite_float(radius, "radius", min_value=0.0)
        eps = _validate_finite_float(tol, "tol", min_value=0.0)
        thresh = r + eps

        n = pts.shape[0]
        dist = _pairwise_euclidean_distances(pts)

        adj: list[set[int]] = [set() for _ in range(n)]
        edges: list[tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if dist[i, j] <= thresh:
                    edges.append((i, j))
                    adj[i].add(j)

        triangles: list[tuple[int, int, int]] = []
        for i, j in edges:
            common = adj[i].intersection(adj[j])
            for k in sorted(common):
                if k > j:
                    triangles.append((i, j, k))

        tetrahedra: list[tuple[int, int, int, int]] = []
        for i, j, k in triangles:
            common_4 = adj[i].intersection(adj[j], adj[k])
            for fourth in sorted(common_4):
                if fourth > k:
                    tetrahedra.append((i, j, k, fourth))

        return cls(
            num_vertices=n,
            edges=edges,
            triangles=triangles,
            tetrahedra=tetrahedra,
            radius=r,
        )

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

    @property
    def boundary_1(self) -> np.ndarray:
        """Exact boundary operator d_1: C_1 -> C_0 with d_1([i, j]) = [j] - [i]."""
        with self._lock:
            if self._boundary_1_cache is None:
                n0 = self._num_vertices
                n1 = len(self._edges)
                b1 = np.zeros((n0, n1), dtype=np.float64)
                for col, (i, j) in enumerate(self._edges):
                    b1[i, col] = -1.0
                    b1[j, col] = 1.0
                self._boundary_1_cache = b1
            return self._boundary_1_cache.copy()

    @property
    def boundary_2(self) -> np.ndarray:
        "Exact boundary operator d_2: C_2 -> C_1 with d_2([i, j, k]) = [j, k] - [i, k] + [i, j]."
        with self._lock:
            if self._boundary_2_cache is None:
                n1 = len(self._edges)
                n2 = len(self._triangles)
                b2 = np.zeros((n1, n2), dtype=np.float64)
                edge_index = {edge: idx for idx, edge in enumerate(self._edges)}
                for col, (i, j, k) in enumerate(self._triangles):
                    b2[edge_index[(j, k)], col] = 1.0
                    b2[edge_index[(i, k)], col] = -1.0
                    b2[edge_index[(i, j)], col] = 1.0
                self._boundary_2_cache = b2
            return self._boundary_2_cache.copy()

    @property
    def boundary_3(self) -> np.ndarray:
        """Return the alternating sum of the four oriented faces of each tetrahedron."""
        with self._lock:
            if self._boundary_3_cache is None:
                n2 = len(self._triangles)
                n3 = len(self._tetrahedra)
                b3 = np.zeros((n2, n3), dtype=np.float64)
                tri_index = {tri: idx for idx, tri in enumerate(self._triangles)}
                for col, (i, j, k, fourth) in enumerate(self._tetrahedra):
                    b3[tri_index[(j, k, fourth)], col] = 1.0
                    b3[tri_index[(i, k, fourth)], col] = -1.0
                    b3[tri_index[(i, j, fourth)], col] = 1.0
                    b3[tri_index[(i, j, k)], col] = -1.0
                self._boundary_3_cache = b3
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
        b1 = self.boundary_1
        b2 = self.boundary_2
        b3 = self.boundary_3
        res = 0.0
        if b1.shape[1] > 0 and b2.shape[1] > 0:
            res = max(res, float(np.linalg.norm(b1 @ b2)))
        if b2.shape[1] > 0 and b3.shape[1] > 0:
            res = max(res, float(np.linalg.norm(b2 @ b3)))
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
        b1 = simplicial_complex.boundary_1
        b2 = simplicial_complex.boundary_2
        b3 = simplicial_complex.boundary_3

        d0 = b1 @ b1.T
        d0 = 0.5 * (d0 + d0.T)

        if b1.shape[1] == 0:
            d1 = np.zeros((0, 0), dtype=np.float64)
        else:
            d1_down = b1.T @ b1
            d1_up = b2 @ b2.T if b2.shape[1] > 0 else np.zeros_like(d1_down)
            d1 = d1_down + d1_up
            d1 = 0.5 * (d1 + d1.T)

        if b2.shape[1] == 0:
            d2 = np.zeros((0, 0), dtype=np.float64)
        else:
            d2_down = b2.T @ b2
            d2_up = b3 @ b3.T if b3.shape[1] > 0 else np.zeros_like(d2_down)
            d2 = d2_down + d2_up
            d2 = 0.5 * (d2 + d2.T)

        self._laplacians: dict[int, np.ndarray] = {0: d0, 1: d1, 2: d2}
        self._eig_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.RLock()

    @property
    def simplicial_complex(self) -> SimplicialComplex:
        return self._complex

    @property
    def delta_0(self) -> np.ndarray:
        """0-th combinatorial Hodge Laplacian Delta_0 = d_1 d_1^T."""
        return self._laplacians[0].copy()

    @property
    def delta_1(self) -> np.ndarray:
        """1-st combinatorial Hodge Laplacian Delta_1 = d_1^T d_1 + d_2 d_2^T."""
        return self._laplacians[1].copy()

    @property
    def delta_2(self) -> np.ndarray:
        """2-nd combinatorial Hodge Laplacian Delta_2 = d_2^T d_2."""
        return self._laplacians[2].copy()

    def laplacian(self, order: int) -> np.ndarray:
        """Return the k-th combinatorial Hodge Laplacian Delta_k for k in {0, 1, 2}."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        return self._laplacians[k].copy()

    def _raw_eigendecomposition(self, order: int) -> tuple[np.ndarray, np.ndarray]:
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        with self._lock:
            if k not in self._eig_cache:
                mat = self._laplacians[k]
                if mat.shape[0] == 0:
                    self._eig_cache[k] = (
                        np.zeros((0,), dtype=np.float64),
                        np.zeros((0, 0), dtype=np.float64),
                    )
                else:
                    evals, evecs = np.linalg.eigh(mat)
                    self._eig_cache[k] = (evals, evecs)
            return self._eig_cache[k]

    def is_symmetric_psd(self, order: int, tol: float = 1e-10) -> bool:
        """Check symmetry and positive semi-definiteness of Delta_k within tol."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        eps = _validate_finite_float(tol, "tol", min_value=0.0)
        mat = self._laplacians[k]
        if mat.shape[0] == 0:
            return True
        sym_err = float(np.max(np.abs(mat - mat.T)))
        if sym_err > eps:
            return False
        evals, _ = self._raw_eigendecomposition(k)
        return bool(np.min(evals) >= -eps)

    def eigenvalues(self, order: int) -> np.ndarray:
        """Return sorted non-negative eigenvalues of Delta_k."""
        evals, _ = self._raw_eigendecomposition(order)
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
        evals, _ = self._raw_eigendecomposition(k)
        if evals.shape[0] == 0:
            return 0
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

        two_pi = 2.0 * math.pi
        angles = np.empty_like(evals, dtype=np.float64)
        for idx, ev in enumerate(evals):
            ev_f = float(ev)
            if ev_f == 0.0 or t_val == 0.0:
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
        max_qubits: int = 10,
    ) -> Circuit:
        """Encode exp(-i * t * Delta_k) as a native OpenQML quantum Circuit."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        t_val = _validate_finite_float(time, "time")
        q_limit = _validate_positive_int(max_qubits, "max_qubits", min_value=1, max_value=14)

        dim = self._laplacians[k].shape[0]
        if dim == 0:
            raise ValidationError(
                f"Cannot build quantum evolution circuit for empty order-{k} Hodge Laplacian."
            )
        num_qubits = max(1, int(math.ceil(math.log2(dim))))
        if num_qubits > q_limit:
            raise ValidationError(
                f"Order-{k} Hodge Laplacian of dimension {dim} requires {num_qubits} qubits, "
                f"exceeding max_qubits={q_limit}."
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
        max_qubits: int = 10,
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
        max_qubits: int = 10,
    ) -> float:
        """Compute survival probability |<psi_0 | exp(-i * t * Delta_k) | psi_0>|^2 via OpenQML."""
        k = _validate_positive_int(order, "order", min_value=0, max_value=2)
        dim = self._laplacians[k].shape[0]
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

    def _resolve_radii(self, points: np.ndarray, radii: Sequence[float] | None) -> np.ndarray:
        if radii is not None:
            return np.sort(
                _validate_float_sequence(radii, "radii", strictly_positive=False, min_value=0.0)
            )
        if self._radii is not None:
            return self._radii.copy()
        dist = _pairwise_euclidean_distances(points)
        upper = dist[np.triu_indices(points.shape[0], k=1)]
        pos = upper[upper > 0.0]
        if pos.size == 0:
            return np.linspace(0.0, 1.0, self._num_auto_radii, dtype=np.float64)
        pos_finite = pos[np.isfinite(pos)]
        max_safe = 0.5 * float(np.finfo(np.float64).max)
        d_max = min(float(np.max(pos_finite)), max_safe) if pos_finite.size > 0 else max_safe
        return np.linspace(0.05 * d_max, 0.95 * d_max, self._num_auto_radii, dtype=np.float64)

    def extract(
        self,
        points: Any,
        *,
        radii: Sequence[float] | None = None,
    ) -> PersistentTopologyReport:
        """Extract persistent Betti curves and quantum heat-kernel topological fingerprint."""
        pts = _validate_point_cloud(points, "points")
        grid = self._resolve_radii(pts, radii)
        times = self._diffusion_times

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

        for i, r in enumerate(grid):
            sc = SimplicialComplex.from_point_cloud(pts, float(r), tol=self._complex_tol)
            max_residual = max(max_residual, sc.chain_complex_residual())
            hodge = QuantumHodgeLaplacian(sc)

            b0, b1 = hodge.betti_numbers(tol=self._tol)
            b0_curve[i] = b0
            b1_curve[i] = b1
            euler_curve[i] = sc.euler_characteristic
            gap0_curve[i] = hodge.spectral_gap(0, tol=self._tol)
            gap1_curve[i] = hodge.spectral_gap(1, tol=self._tol)

            for j, t_val in enumerate(times):
                t_float = float(t_val)
                heat0[i, j] = hodge.heat_kernel_trace(0, t_float)
                heat1[i, j] = hodge.heat_kernel_trace(1, t_float)
                ent0[i, j] = hodge.spectral_entropy(0, t_float)
                ent1[i, j] = hodge.spectral_entropy(1, t_float)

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
            num_vertices=pts.shape[0],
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
            dist_b = _pairwise_euclidean_distances(pts_b)
            upper = dist_b[np.triu_indices(pts_b.shape[0], k=1)]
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
