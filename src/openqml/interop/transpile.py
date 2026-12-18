"""Hardware-aware transpilation: LightSABRE bidirectional SWAP routing, Weyl-chamber KAK, and
native basis lowering.
"""

from __future__ import annotations

import cmath
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, Circuit, Operation, expression
from ..ir.zx_opt import optimize_zx

# Magic basis M for SU(4) Cartan / KAK decomposition
_MAGIC = (1.0 / math.sqrt(2.0)) * np.array(
    [
        [1.0, 1.0j, 0.0, 0.0],
        [0.0, 0.0, 1.0j, 1.0],
        [0.0, 0.0, 1.0j, -1.0],
        [1.0, -1.0j, 0.0, 0.0],
    ],
    dtype=np.complex128,
)
_MAGIC_DAG = _MAGIC.conj().T
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_H2 = _INV_SQRT2 * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
# IBM Eagle echoed cross-resonance gate ECR = (X ⊗ I - Y ⊗ X) / sqrt(2) in MSB-first wire order.
_ECR_MATRIX = _INV_SQRT2 * np.array(
    [
        [0.0, 0.0, 1.0, 1.0j],
        [0.0, 0.0, 1.0j, 1.0],
        [1.0, -1.0j, 0.0, 0.0],
        [-1.0j, 1.0, 0.0, 0.0],
    ],
    dtype=np.complex128,
)
_ECR_MATRIX_TUPLE = tuple(tuple(complex(x) for x in row) for row in _ECR_MATRIX)

_PI = math.pi
_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_QUARTER_PI = 0.25 * math.pi

# Pre-interned constant Expression objects for common native gate angles
_EXPR_ZERO = expression(0.0)
_EXPR_PI = expression(_PI)
_EXPR_NEG_PI = expression(-_PI)
_EXPR_HALF_PI = expression(_HALF_PI)
_EXPR_NEG_HALF_PI = expression(-_HALF_PI)
_EXPR_QUARTER_PI = expression(_QUARTER_PI)
_EXPR_NEG_QUARTER_PI = expression(-_QUARTER_PI)

# Fixed 2x2 matrices as flat 4-tuples (u00, u01, u10, u11) for zero-allocation 1Q algebra
_Mat2 = tuple[complex, complex, complex, complex]
_MAT_H: _Mat2 = (_INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, -_INV_SQRT2 + 0.0j)
_MAT_S: _Mat2 = (1.0 + 0.0j, 0.0j, 0.0j, 1.0j)
_MAT_X: _Mat2 = (0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j)
_FIXED_1Q_MATRICES: dict[str, _Mat2] = {
    "id": (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j),
    "h": _MAT_H,
    "x": _MAT_X,
    "y": (0.0j, -1.0j, 1.0j, 0.0j),
    "z": (1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j),
    "s": _MAT_S,
    "sdg": (1.0 + 0.0j, 0.0j, 0.0j, -1.0j),
    "sx": (0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j),
    "sxdg": (0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j),
    "t": (1.0 + 0.0j, 0.0j, 0.0j, complex(_INV_SQRT2, _INV_SQRT2)),
    "tdg": (1.0 + 0.0j, 0.0j, 0.0j, complex(_INV_SQRT2, -_INV_SQRT2)),
}

_DIRECTIVE_OPS = frozenset(
    {
        "measure",
        "reset",
        "barrier",
        "classical_set",
        "break_loop",
        "continue_loop",
        "index_error",
        "if_else",
        "while_loop",
    }
)
_PASS_THROUGH_NON_BLOCK = frozenset(
    {
        "measure",
        "reset",
        "barrier",
        "classical_set",
        "break_loop",
        "continue_loop",
        "index_error",
    }
)
_CLASSICAL_SERIAL_OPS = frozenset({"classical_set", "break_loop", "continue_loop", "index_error"})


def _is_ecr_unitary(op: Operation) -> bool:
    if op.name != "unitary" or len(op.qubits) != 2 or op.matrix is None:
        return False
    return bool(np.allclose(np.asarray(op.matrix, dtype=np.complex128), _ECR_MATRIX, atol=1e-10))


@dataclass(frozen=True)
class _TopologyCache:
    """Precomputed flat-array topology data cached per (num_qubits, coupling_edges)."""

    adj_lists: tuple[tuple[int, ...], ...]
    adj_sets: tuple[frozenset[int], ...]
    adj_edges: tuple[tuple[tuple[int, int, int], ...], ...]
    num_edges: int
    dist_hop: np.ndarray
    dist_hop_rows: tuple[tuple[float, ...], ...]
    components: tuple[tuple[int, ...], ...]


@lru_cache(maxsize=64)
def _cached_topology(
    num_qubits: int, coupling_edges: tuple[tuple[int, int], ...]
) -> _TopologyCache:
    adj_raw: list[set[int]] = [set() for _ in range(num_qubits)]
    unique_edges: set[tuple[int, int]] = set()
    for u, v in coupling_edges:
        adj_raw[u].add(v)
        adj_raw[v].add(u)
        if u != v:
            unique_edges.add((u, v) if u < v else (v, u))
    adj_lists = tuple(tuple(sorted(s)) for s in adj_raw)
    adj_sets = tuple(frozenset(s) for s in adj_raw)

    sorted_edges = sorted(unique_edges)
    edge_to_id = {e: eid for eid, e in enumerate(sorted_edges)}
    adj_edges_list: list[tuple[tuple[int, int, int], ...]] = []
    for p in range(num_qubits):
        inc: list[tuple[int, int, int]] = []
        for nbr in adj_lists[p]:
            e = (p, nbr) if p < nbr else (nbr, p)
            inc.append((e[0], e[1], edge_to_id[e]))
        adj_edges_list.append(tuple(inc))
    adj_edges = tuple(adj_edges_list)

    inf = float("inf")
    dist_rows_list: list[tuple[float, ...]] = []
    for s in range(num_qubits):
        row = [inf] * num_qubits
        row[s] = 0.0
        q = deque([s])
        while q:
            u = q.popleft()
            next_d = row[u] + 1.0
            for v in adj_lists[u]:
                if row[v] > next_d:
                    row[v] = next_d
                    q.append(v)
        dist_rows_list.append(tuple(row))
    dist_hop_rows = tuple(dist_rows_list)
    dist_hop = np.array(dist_hop_rows, dtype=np.float64)
    dist_hop.flags.writeable = False

    visited = [False] * num_qubits
    comps: list[tuple[int, ...]] = []
    for node in range(num_qubits):
        if visited[node]:
            continue
        comp: list[int] = []
        q_cc = deque([node])
        visited[node] = True
        while q_cc:
            cur = q_cc.popleft()
            comp.append(cur)
            for nxt in adj_lists[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q_cc.append(nxt)
        comp.sort()
        comps.append(tuple(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))

    return _TopologyCache(
        adj_lists=adj_lists,
        adj_sets=adj_sets,
        adj_edges=adj_edges,
        num_edges=len(sorted_edges),
        dist_hop=dist_hop,
        dist_hop_rows=dist_hop_rows,
        components=tuple(comps),
    )


@lru_cache(maxsize=64)
def _cached_weighted_distance(
    num_qubits: int,
    coupling_edges: tuple[tuple[int, int], ...],
    edge_errors_key: tuple[tuple[tuple[int, int], float], ...],
    error_weight: float,
    eps_clip: float = 1e-12,
) -> tuple[np.ndarray, tuple[tuple[float, ...], ...]]:
    err_map = dict(edge_errors_key)
    cost = np.full((num_qubits, num_qubits), float("inf"), dtype=np.float64)
    np.fill_diagonal(cost, 0.0)
    for u, v in coupling_edges:
        e = float(err_map.get((u, v), err_map.get((v, u), 0.0)))
        if not (0.0 <= e < 1.0) or not math.isfinite(e):
            raise ValidationError(f"Edge error for ({u}, {v}) must lie in [0, 1), got {e}.")
        err_cost = -math.log(max(1.0 - e, eps_clip)) if e > 0.0 else 0.0
        w = (1.0 - error_weight) * 1.0 + error_weight * (1.0 + err_cost)
        cost[u, v] = w
        cost[v, u] = w
    dist = cost
    for k in range(num_qubits):
        dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
    dist.flags.writeable = False
    dist_rows = tuple(tuple(row) for row in dist.tolist())
    return dist, dist_rows


@dataclass(frozen=True)
class BackendTarget:
    """Hardware topology and native gate basis specification."""

    name: str
    num_qubits: int
    coupling_edges: tuple[tuple[int, int], ...]
    basis_gates: frozenset[str]
    edge_errors: Mapping[tuple[int, int], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.num_qubits, bool) or int(self.num_qubits) < 1:
            raise ValidationError(f"num_qubits must be an integer >= 1; got {self.num_qubits!r}.")
        nq = int(self.num_qubits)
        object.__setattr__(self, "num_qubits", nq)
        edges_norm: list[tuple[int, int]] = []
        for u_raw, v_raw in self.coupling_edges:
            u, v = int(u_raw), int(v_raw)
            if u < 0 or u >= nq or v < 0 or v >= nq:
                raise ValidationError(f"Coupling edge ({u}, {v}) out of range for num_qubits={nq}.")
            if u == v:
                raise ValidationError(f"Self-loop coupling edge ({u}, {v}) is not allowed.")
            edges_norm.append((u, v))
        object.__setattr__(self, "coupling_edges", tuple(edges_norm))
        if not isinstance(self.basis_gates, frozenset):
            object.__setattr__(self, "basis_gates", frozenset(self.basis_gates))

    @classmethod
    def line(cls, num_qubits: int, *, basis: str = "ibm_heron") -> BackendTarget:
        edges = tuple((i, i + 1) for i in range(num_qubits - 1))
        return cls._from_preset(f"line_{num_qubits}", num_qubits, edges, basis)

    @classmethod
    def grid(cls, rows: int, cols: int, *, basis: str = "google_willow") -> BackendTarget:
        edges = []
        for r in range(rows):
            for c in range(cols):
                u = r * cols + c
                if c + 1 < cols:
                    edges.append((u, u + 1))
                if r + 1 < rows:
                    edges.append((u, u + cols))
        return cls._from_preset(f"grid_{rows}x{cols}", rows * cols, tuple(edges), basis)

    @classmethod
    def ibm_heron(
        cls, num_qubits: int = 16, edges: Sequence[tuple[int, int]] | None = None
    ) -> BackendTarget:
        if edges is None:
            edges = [(i, i + 1) for i in range(num_qubits - 1)]
        return cls(
            name="ibm_heron",
            num_qubits=num_qubits,
            coupling_edges=tuple((min(u, v), max(u, v)) for u, v in edges),
            basis_gates=frozenset({"cz", "rz", "sx", "x"}),
        )

    @classmethod
    def ionq_forte(cls, num_qubits: int = 12) -> BackendTarget:
        edges = tuple((i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits))
        return cls(
            name="ionq_forte",
            num_qubits=num_qubits,
            coupling_edges=edges,
            basis_gates=frozenset({"rxx", "rz", "rx", "ry"}),
        )

    @classmethod
    def google_willow(cls, rows: int = 3, cols: int = 4) -> BackendTarget:
        return cls.grid(rows, cols, basis="google_willow")

    @classmethod
    def _from_preset(
        cls, name: str, num_qubits: int, edges: tuple[tuple[int, int], ...], basis: str
    ) -> BackendTarget:
        if basis == "ibm_heron":
            bg = frozenset({"cz", "rz", "sx", "x"})
        elif basis == "google_willow":
            bg = frozenset({"cz", "rz", "rx", "ry"})
        elif basis == "ionq_forte":
            bg = frozenset({"rxx", "rz", "rx", "ry"})
        elif basis in ("cx", "default"):
            bg = frozenset({"cx", "rz", "sx", "x"})
        else:
            raise ValidationError(
                f"Unknown hardware basis preset {basis!r}; expected one of "
                "'ibm_heron', 'google_willow', 'ionq_forte', or 'cx'."
            )
        return cls(name=name, num_qubits=num_qubits, coupling_edges=edges, basis_gates=bg)

    def _get_topology(self) -> _TopologyCache:
        return _cached_topology(self.num_qubits, self.coupling_edges)

    def _get_dist_rows(self, *, error_weight: float = 0.0) -> tuple[tuple[float, ...], ...]:
        if error_weight <= 0.0 or not self.edge_errors:
            return self._get_topology().dist_hop_rows
        err_key = tuple(sorted((k, float(v)) for k, v in self.edge_errors.items()))
        _, rows = _cached_weighted_distance(
            self.num_qubits, self.coupling_edges, err_key, float(error_weight)
        )
        return rows

    def adjacency(self) -> dict[int, set[int]]:
        topo = self._get_topology()
        return {i: set(nbrs) for i, nbrs in enumerate(topo.adj_lists)}

    def edge_cost_matrix(self, *, error_weight: float = 0.0, eps_clip: float = 1e-12) -> np.ndarray:
        """Return adjacency cost matrix blending hop count and -ln(1 - e_uv) infidelity."""
        n = self.num_qubits
        cost = np.full((n, n), float("inf"), dtype=np.float64)
        np.fill_diagonal(cost, 0.0)
        for u, v in self.coupling_edges:
            e = float(self.edge_errors.get((u, v), self.edge_errors.get((v, u), 0.0)))
            if not (0.0 <= e < 1.0) or not math.isfinite(e):
                raise ValidationError(f"Edge error for ({u}, {v}) must lie in [0, 1), got {e}.")
            err_cost = -math.log(max(1.0 - e, eps_clip)) if e > 0.0 else 0.0
            w = (1.0 - error_weight) * 1.0 + error_weight * (1.0 + err_cost)
            cost[u, v] = w
            cost[v, u] = w
        return cost

    def distance_matrix(self, *, error_weight: float = 0.0) -> np.ndarray:
        """All-pairs shortest-path distances (hop or fidelity-weighted -ln(1 - e_uv))."""
        if error_weight <= 0.0 or not self.edge_errors:
            return self._get_topology().dist_hop.copy()
        err_key = tuple(sorted((k, float(v)) for k, v in self.edge_errors.items()))
        dist, _ = _cached_weighted_distance(
            self.num_qubits, self.coupling_edges, err_key, float(error_weight)
        )
        return dist.copy()


@dataclass(frozen=True)
class KAKDecomposition:
    """Canonical SU(4) Cartan/KAK decomposition in the Weyl chamber."""

    coordinates: tuple[float, float, float]  # (c_x, c_y, c_z) in Weyl chamber
    global_phase: float
    left_single: tuple[np.ndarray, np.ndarray]  # (A1, B1) in SU(2)
    right_single: tuple[np.ndarray, np.ndarray]  # (A2, B2) in SU(2)
    min_cnot_count: int


def _su2_zyz_angles_tuple(
    u00: complex, u01: complex, u10: complex, u11: complex
) -> tuple[float, float, float, float]:
    """Gimbal-lock-free ZYZ Euler decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam)."""
    det = u00 * u11 - u01 * u10
    alpha = 0.5 * cmath.phase(det)
    phase = complex(math.cos(-alpha), math.sin(-alpha))
    v00 = u00 * phase
    v01 = u01 * phase
    v10 = u10 * phase
    v11 = u11 * phase
    theta = 2.0 * math.atan2(abs(v01), abs(v00))
    if theta < 1e-12:
        return 2.0 * cmath.phase(v11), 0.0, 0.0, alpha
    if abs(_PI - theta) < 1e-12:
        return 2.0 * cmath.phase(v10), _PI, 0.0, alpha
    sum_half = -cmath.phase(v00)
    diff_half = cmath.phase(v10)
    return sum_half + diff_half, theta, sum_half - diff_half, alpha


def _su2_zyz_angles(U: np.ndarray) -> tuple[float, float, float, float]:
    """Gimbal-lock-free ZYZ Euler decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam)."""
    u = np.asarray(U, dtype=np.complex128)
    if u.shape != (2, 2) or not np.all(np.isfinite(u)):
        raise ValidationError("Single-qubit unitary must be a finite (2, 2) matrix.")
    return _su2_zyz_angles_tuple(
        complex(u[0, 0]), complex(u[0, 1]), complex(u[1, 0]), complex(u[1, 1])
    )


def _matmul_2x2(a: _Mat2, b: _Mat2) -> _Mat2:
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    )


def _is_identity_2x2(m: _Mat2) -> bool:
    return abs(m[1]) < 1e-12 and abs(m[2]) < 1e-12 and abs(m[0] - m[3]) < 1e-12


def _eval_const_param(p: Any) -> float:
    return float(p.constant) if p.is_affine else float(p.evaluate({}))


def _rot_1q_matrix(name: str, angle: float) -> _Mat2:
    half = 0.5 * angle
    c = math.cos(half)
    s = math.sin(half)
    if name == "rz":
        return (complex(c, -s), 0.0j, 0.0j, complex(c, s))
    if name == "ry":
        return (complex(c, 0.0), complex(-s, 0.0), complex(s, 0.0), complex(c, 0.0))
    return (complex(c, 0.0), complex(0.0, -s), complex(0.0, -s), complex(c, 0.0))


def _gate_1q_matrix_tuple(op: Operation) -> _Mat2 | None:
    """Return exact 2x2 matrix tuple for a numeric 1-qubit gate, or None if not supported."""
    name = op.name
    fixed = _FIXED_1Q_MATRICES.get(name)
    if fixed is not None:
        return fixed
    if name in ("rz", "ry", "rx"):
        return _rot_1q_matrix(name, _eval_const_param(op.params[0]))
    if name == "p":
        lam = _eval_const_param(op.params[0])
        return (1.0 + 0.0j, 0.0j, 0.0j, complex(math.cos(lam), math.sin(lam)))
    if name == "u":
        th = _eval_const_param(op.params[0])
        ph = _eval_const_param(op.params[1])
        la = _eval_const_param(op.params[2])
        c = math.cos(0.5 * th)
        s = math.sin(0.5 * th)
        return (
            complex(c, 0.0),
            complex(-math.cos(la) * s, -math.sin(la) * s),
            complex(math.cos(ph) * s, math.sin(ph) * s),
            complex(math.cos(ph + la) * c, math.sin(ph + la) * c),
        )
    if name == "unitary" and op.matrix is not None:
        m = op.matrix
        return (complex(m[0][0]), complex(m[0][1]), complex(m[1][0]), complex(m[1][1]))
    return None


def _so4_to_su2_pair(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor Q in SO(4) as M^dag (A kron B) M with A, B in SU(2)."""
    U = _MAGIC @ Q @ _MAGIC_DAG
    blocks = U.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u_svd, s_svd, vh_svd = np.linalg.svd(blocks)
    scale = math.sqrt(float(s_svd[0]))
    A = u_svd[:, 0].reshape(2, 2) * scale
    B = vh_svd[0, :].reshape(2, 2) * scale
    A = A / np.sqrt(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    B = B / np.sqrt(B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
    return A, B


def kak_decompose(unitary: np.ndarray) -> KAKDecomposition:
    """Exact Weyl-chamber KAK decomposition of any 4x4 unitary U in U(4).

    Uses real-symmetric simultaneous diagonalization of Re(U_M^T U_M) and
    Im(U_M^T U_M) via eigh so degenerate gates (SWAP, iSWAP, CZ, CNOT) remain
    strictly real-orthogonal in SO(4) without complex eigenvector instability.
    """
    U = np.asarray(unitary, dtype=np.complex128)
    if U.shape != (4, 4) or not np.all(np.isfinite(U)):
        raise ValidationError("kak_decompose requires a finite (4, 4) unitary matrix.")
    if float(np.linalg.norm(U.conj().T @ U - np.eye(4), ord="fro")) > 1e-8:
        raise ValidationError("kak_decompose requires a unitary (4, 4) matrix.")
    det = np.linalg.det(U)
    gphase = 0.25 * float(np.angle(det))
    U_su4 = U * np.exp(-1.0j * gphase)

    U_m = _MAGIC_DAG @ U_su4 @ _MAGIC
    M = U_m.T @ U_m
    A = np.real(M)
    B = np.imag(M)
    comb = 0.7316888688738209 * A + 0.6816387600233341 * B
    _, Q_R = np.linalg.eigh(0.5 * (comb + comb.T))
    if np.linalg.det(Q_R) < 0:
        Q_R[:, 0] = -Q_R[:, 0]

    D2 = np.diag(Q_R.T @ M @ Q_R)
    phis = 0.5 * np.angle(D2)
    total_phi = float(np.sum(phis))
    k_wrap = round(total_phi / _TWO_PI)
    phis[0] -= total_phi - _TWO_PI * k_wrap
    D = np.exp(1.0j * phis)

    Q_L = np.real(U_m @ Q_R @ np.diag(D.conj()))
    if np.linalg.det(Q_L) < 0:
        Q_L[:, 0] = -Q_L[:, 0]
        D[0] = -D[0]
        phis[0] = float(np.angle(D[0]))

    cx_raw = 0.5 * float(phis[0] + phis[2])
    cy_raw = 0.5 * float(phis[1] + phis[2])
    cz_raw = 0.5 * float(phis[0] + phis[1])

    c_mod = [math.remainder(c, _HALF_PI) for c in (cx_raw, cy_raw, cz_raw)]
    abs_sorted = sorted((abs(c) for c in c_mod), reverse=True)
    cx_w, cy_w, cz_w = float(abs_sorted[0]), float(abs_sorted[1]), float(abs_sorted[2])
    tol = 1e-7
    if cx_w < tol:
        min_cx = 0
    elif abs(cx_w - _QUARTER_PI) < tol and cy_w < tol and abs(cz_w) < tol:
        min_cx = 1
    elif abs(cz_w) < tol:
        min_cx = 2
    else:
        min_cx = 3

    A1, B1 = _so4_to_su2_pair(Q_L)
    A2, B2 = _so4_to_su2_pair(Q_R.T)
    s1 = (
        -1
        if float(np.real(np.trace(np.kron(A1, B1).conj().T @ (_MAGIC @ Q_L @ _MAGIC_DAG)))) < 0.0
        else 1
    )
    s2 = (
        -1
        if float(np.real(np.trace(np.kron(A2, B2).conj().T @ (_MAGIC @ Q_R.T @ _MAGIC_DAG)))) < 0.0
        else 1
    )
    if s1 * s2 < 0:
        gphase = math.remainder(gphase + _PI, _TWO_PI)
    return KAKDecomposition(
        coordinates=(float(cx_raw), float(cy_raw), float(cz_raw)),
        global_phase=gphase,
        left_single=(A1, B1),
        right_single=(A2, B2),
        min_cnot_count=min_cx,
    )


def _wrap_angle_2pi(angle: float) -> tuple[float, float]:
    """Wrap rotation angle to (-pi, pi] and return (wrapped, phase_shift)."""
    k = round(angle / _TWO_PI)
    if k == 0:
        return angle, 0.0
    return angle - k * _TWO_PI, (_PI if (k & 1) else 0.0)


def _append_1q_ibm_heron(
    ops_out: list[Operation],
    q: int,
    u00: complex,
    u01: complex,
    u10: complex,
    u11: complex,
    *,
    allow_x: bool = True,
    sx_op: Operation | None = None,
    x_op: Operation | None = None,
) -> float:
    """Append {RZ, SX, X} ops for arbitrary 1Q unitary to ops_out and return global phase delta."""
    phi, theta, lam, alpha = _su2_zyz_angles_tuple(u00, u01, u10, u11)
    q_tup = (q,)
    if abs(theta) < 1e-12:
        ang, w = _wrap_angle_2pi(phi + lam)
        if abs(ang) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang,)))
        return alpha + w
    if abs(theta - _PI) < 1e-12:
        ang_l, wl = _wrap_angle_2pi(lam)
        if abs(ang_l) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_l,)))
        if allow_x:
            ops_out.append(x_op if x_op is not None else Operation("x", q_tup))
        else:
            op_sx = sx_op if sx_op is not None else Operation("sx", q_tup)
            ops_out.append(op_sx)
            ops_out.append(op_sx)
        ang_p, wp = _wrap_angle_2pi(phi + _PI)
        if abs(ang_p) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_p,)))
        return alpha - _HALF_PI + wl + wp
    if abs(theta - _HALF_PI) < 1e-12:
        ang_l, wl = _wrap_angle_2pi(lam - _HALF_PI)
        if abs(ang_l) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_l,)))
        ops_out.append(sx_op if sx_op is not None else Operation("sx", q_tup))
        ang_p, wp = _wrap_angle_2pi(phi + _HALF_PI)
        if abs(ang_p) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_p,)))
        return alpha - _QUARTER_PI + wl + wp
    op_sx = sx_op if sx_op is not None else Operation("sx", q_tup)
    ang_l, wl = _wrap_angle_2pi(lam)
    if abs(ang_l) > 1e-12:
        ops_out.append(Operation("rz", q_tup, (ang_l,)))
    ops_out.append(op_sx)
    ang_t, wt = _wrap_angle_2pi(theta + _PI)
    ops_out.append(Operation("rz", q_tup, (ang_t,)))
    ops_out.append(op_sx)
    ang_p, wp = _wrap_angle_2pi(phi + _PI)
    if abs(ang_p) > 1e-12:
        ops_out.append(Operation("rz", q_tup, (ang_p,)))
    return alpha + _HALF_PI + wl + wt + wp


def _emit_1q_ibm_heron(circuit: Circuit, q: int, U: np.ndarray, *, allow_x: bool = True) -> Circuit:
    """Lower arbitrary 1Q unitary to {RZ, SX, X} (IBM Heron/Eagle native basis)."""
    u = np.asarray(U, dtype=np.complex128)
    if u.shape != (2, 2) or not np.all(np.isfinite(u)):
        raise ValidationError("Single-qubit unitary must be a finite (2, 2) matrix.")
    ops: list[Operation] = []
    phase = _append_1q_ibm_heron(
        ops,
        q,
        complex(u[0, 0]),
        complex(u[0, 1]),
        complex(u[1, 0]),
        complex(u[1, 1]),
        allow_x=allow_x,
    )
    for op in ops:
        circuit = circuit.append(op)
    phase_rem = math.remainder(phase, _TWO_PI)
    if abs(phase_rem) > 1e-12:
        circuit = Circuit(
            circuit.num_qubits,
            operations=circuit.operations,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase + phase_rem,
        )
    return circuit


def _append_1q_zyz(
    ops_out: list[Operation], q: int, u00: complex, u01: complex, u10: complex, u11: complex
) -> float:
    """Append {RZ, RY} ops for arbitrary 1Q unitary via ZYZ Euler decomposition."""
    phi, theta, lam, alpha = _su2_zyz_angles_tuple(u00, u01, u10, u11)
    q_tup = (q,)
    if abs(theta) < 1e-12:
        ang, w = _wrap_angle_2pi(phi + lam)
        if abs(ang) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang,)))
        return alpha + w
    ang_lam, wl = _wrap_angle_2pi(lam)
    if abs(ang_lam) > 1e-12:
        ops_out.append(Operation("rz", q_tup, (ang_lam,)))
    ops_out.append(Operation("ry", q_tup, (theta,)))
    ang_phi, wp = _wrap_angle_2pi(phi)
    if abs(ang_phi) > 1e-12:
        ops_out.append(Operation("rz", q_tup, (ang_phi,)))
    return alpha + wl + wp


def _emit_1q_zyz(circuit: Circuit, q: int, U: np.ndarray) -> Circuit:
    """Lower arbitrary 1Q unitary to {RZ, RY} via ZYZ Euler decomposition."""
    u = np.asarray(U, dtype=np.complex128)
    if u.shape != (2, 2) or not np.all(np.isfinite(u)):
        raise ValidationError("Single-qubit unitary must be a finite (2, 2) matrix.")
    ops: list[Operation] = []
    phase = _append_1q_zyz(
        ops, q, complex(u[0, 0]), complex(u[0, 1]), complex(u[1, 0]), complex(u[1, 1])
    )
    for op in ops:
        circuit = circuit.append(op)
    phase_rem = math.remainder(phase, _TWO_PI)
    if abs(phase_rem) > 1e-12:
        circuit = Circuit(
            circuit.num_qubits,
            operations=circuit.operations,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase + phase_rem,
        )
    return circuit


def _classify_1q_basis(bg: frozenset[str]) -> str | None:
    if "u" in bg:
        return "u"
    if "u3" in bg:
        return "u3"
    if "sx" in bg and "rz" in bg:
        return "sx_rz_x" if "x" in bg else "sx_rz"
    if "ry" in bg and "rz" in bg:
        return "ry_rz"
    if "rx" in bg and "rz" in bg:
        return "rx_rz"
    if "h" in bg and "rz" in bg:
        return "h_rz"
    if "rx" in bg and "ry" in bg:
        return "rx_ry"
    return None


def _append_1q_native(
    ops_out: list[Operation],
    q: int,
    mat: _Mat2,
    mode: str,
    *,
    sx_op: Operation | None = None,
    x_op: Operation | None = None,
) -> float:
    """Emit minimal native 1Q gates for 2x2 unitary tuple `mat` in `mode` and return phase delta."""
    u00, u01, u10, u11 = mat
    q_tup = (q,)
    if mode == "sx_rz_x":
        return _append_1q_ibm_heron(
            ops_out, q, u00, u01, u10, u11, allow_x=True, sx_op=sx_op, x_op=x_op
        )
    if mode == "sx_rz":
        return _append_1q_ibm_heron(
            ops_out, q, u00, u01, u10, u11, allow_x=False, sx_op=sx_op, x_op=x_op
        )
    if mode == "ry_rz":
        return _append_1q_zyz(ops_out, q, u00, u01, u10, u11)
    if mode == "u" or mode == "u3":
        phi, theta, lam, alpha = _su2_zyz_angles_tuple(u00, u01, u10, u11)
        if abs(theta) < 1e-12:
            ang, w = _wrap_angle_2pi(phi + lam)
            if abs(ang) < 1e-12:
                return alpha + w
        ops_out.append(Operation(mode, q_tup, (theta, phi, lam)))
        return alpha - 0.5 * (phi + lam)
    if mode == "rx_rz":
        phi, theta, lam, alpha = _su2_zyz_angles_tuple(u00, u01, u10, u11)
        if abs(theta) < 1e-12:
            ang, w = _wrap_angle_2pi(phi + lam)
            if abs(ang) > 1e-12:
                ops_out.append(Operation("rz", q_tup, (ang,)))
            return alpha + w
        ang_lam, wl = _wrap_angle_2pi(lam - _HALF_PI)
        if abs(ang_lam) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_lam,)))
        ops_out.append(Operation("rx", q_tup, (theta,)))
        ang_phi, wp = _wrap_angle_2pi(phi + _HALF_PI)
        if abs(ang_phi) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_phi,)))
        return alpha + wl + wp
    if mode == "h_rz":
        phi, theta, lam, alpha = _su2_zyz_angles_tuple(u00, u01, u10, u11)
        if abs(theta) < 1e-12:
            ang, w = _wrap_angle_2pi(phi + lam)
            if abs(ang) > 1e-12:
                ops_out.append(Operation("rz", q_tup, (ang,)))
            return alpha + w
        ang_lam, wl = _wrap_angle_2pi(lam - _HALF_PI)
        if abs(ang_lam) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_lam,)))
        ops_out.append(Operation("h", q_tup))
        ops_out.append(Operation("rz", q_tup, (theta,)))
        ops_out.append(Operation("h", q_tup))
        ang_phi, wp = _wrap_angle_2pi(phi + _HALF_PI)
        if abs(ang_phi) > 1e-12:
            ops_out.append(Operation("rz", q_tup, (ang_phi,)))
        return alpha + wl + wp
    huh = _matmul_2x2(_matmul_2x2(_MAT_H, mat), _MAT_H)
    alpha, neg_beta, gamma, gphase = _su2_zyz_angles_tuple(*huh)
    beta = -neg_beta
    if abs(beta) < 1e-12:
        ang, w = _wrap_angle_2pi(alpha + gamma)
        if abs(ang) > 1e-12:
            ops_out.append(Operation("rx", q_tup, (ang,)))
        return gphase + w
    ang_gamma, wg = _wrap_angle_2pi(gamma)
    if abs(ang_gamma) > 1e-12:
        ops_out.append(Operation("rx", q_tup, (ang_gamma,)))
    ops_out.append(Operation("ry", q_tup, (beta,)))
    ang_alpha, wa = _wrap_angle_2pi(alpha)
    if abs(ang_alpha) > 1e-12:
        ops_out.append(Operation("rx", q_tup, (ang_alpha,)))
    return gphase + wg + wa


def _decompose_multi_qubit(circuit: Circuit) -> Circuit:
    """Decompose 3-qubit gates (ccx, cswap) into exact 1Q/2Q gates prior to routing."""
    needs_decomp = any(op.blocks or len(op.qubits) > 2 for op in circuit.operations)
    if not needs_decomp:
        return circuit
    ops_out: list[Operation] = []
    phase_delta = 0.0
    for op in circuit.operations:
        if op.blocks:
            decomposed_blocks = tuple(_decompose_multi_qubit(b) for b in op.blocks)
            ops_out.append(
                Operation(
                    op.name,
                    op.qubits,
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    decomposed_blocks,
                )
            )
            continue
        if op.name == "ccx":
            a, b, c = op.qubits
            ops_out.extend(
                (
                    Operation("h", (c,)),
                    Operation("cx", (b, c)),
                    Operation("tdg", (c,)),
                    Operation("cx", (a, c)),
                    Operation("t", (c,)),
                    Operation("cx", (b, c)),
                    Operation("tdg", (c,)),
                    Operation("cx", (a, c)),
                    Operation("t", (b,)),
                    Operation("t", (c,)),
                    Operation("h", (c,)),
                    Operation("cx", (a, b)),
                    Operation("t", (a,)),
                    Operation("tdg", (b,)),
                    Operation("cx", (a, b)),
                )
            )
            continue
        if op.name == "cswap":
            a, b, c = op.qubits
            ops_out.extend(
                (
                    Operation("cx", (c, b)),
                    Operation("h", (c,)),
                    Operation("cx", (b, c)),
                    Operation("tdg", (c,)),
                    Operation("cx", (a, c)),
                    Operation("t", (c,)),
                    Operation("cx", (b, c)),
                    Operation("tdg", (c,)),
                    Operation("cx", (a, c)),
                    Operation("t", (b,)),
                    Operation("t", (c,)),
                    Operation("h", (c,)),
                    Operation("cx", (a, b)),
                    Operation("t", (a,)),
                    Operation("tdg", (b,)),
                    Operation("cx", (a, b)),
                    Operation("cx", (c, b)),
                )
            )
            continue
        if op.name == "unitary" and len(op.qubits) > 2 and op.matrix is not None:
            from .gate_synthesis import qsd_decompose

            sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128), qubits=op.qubits)
            ops_out.extend(sub.operations)
            phase_delta = phase_delta + sub.global_phase
            continue
        ops_out.append(op)
    return Circuit(
        circuit.num_qubits,
        operations=tuple(ops_out),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase + phase_delta,
    )


def _lower_ops_to_basis(
    operations: Sequence[Operation],
    target: BackendTarget,
    *,
    fuse: bool = False,
) -> tuple[list[Operation], Any]:
    """Lower operations into target.basis_gates with optional single-pass 1Q fusion & 2Q cancel."""
    bg = target.basis_gates
    n_phys = target.num_qubits
    mode_1q = _classify_1q_basis(bg)
    do_fuse_1q = fuse and (mode_1q is not None)
    has_cx = "cx" in bg
    has_cz = "cz" in bg
    has_rzz = "rzz" in bg
    has_rxx = "rxx" in bg
    has_ecr = "ecr" in bg
    has_iswap = "iswap" in bg
    has_sx = "sx" in bg
    has_x = "x" in bg

    def _compile_fixed_specs(name: str) -> tuple[tuple[tuple[str, tuple[Any, ...]], ...], float]:
        if name in bg or mode_1q is None:
            return ((name, ()),), 0.0
        tmp: list[Operation] = []
        ph = _append_1q_native(tmp, 0, _FIXED_1Q_MATRICES[name], mode_1q)
        return tuple((o.name, o.params) for o in tmp), ph

    spec_h, phase_h = _compile_fixed_specs("h")
    spec_s, phase_s = _compile_fixed_specs("s")
    spec_x, phase_x = _compile_fixed_specs("x")
    phase_const = 0.0
    phase_expr: Any = None

    def _add_phase_expr(expr_delta: Any) -> None:
        nonlocal phase_expr
        phase_expr = expr_delta if phase_expr is None else (phase_expr + expr_delta)

    h_ops_by_q: list[tuple[Operation, ...] | None] = [None] * n_phys
    s_ops_by_q: list[tuple[Operation, ...] | None] = [None] * n_phys
    x_ops_by_q: list[tuple[Operation, ...] | None] = [None] * n_phys
    sx_op_by_q: list[Operation | None] = [None] * n_phys
    x_single_by_q: list[Operation | None] = [None] * n_phys
    cz_cache: dict[tuple[int, int], Operation] = {}
    cx_cache: dict[tuple[int, int], Operation] = {}
    rzz_half_pi_cache: dict[tuple[int, int], Operation] = {}
    rxx_half_pi_cache: dict[tuple[int, int], Operation] = {}
    iswap_cache: dict[tuple[int, int], Operation] = {}
    const_1q_cache: dict[tuple[str, float, int], tuple[tuple[Operation, ...], float]] = {}

    # Output buffer (None tombstones only used when fuse=True)
    ops_out: list[Operation | None] = []
    # Single-pass 1Q fusion & cascading 2Q cancellation state (used when fuse=True)
    acc_mat: list[_Mat2 | None] = [None] * n_phys
    acc_tag: list[str | None] = [None] * n_phys  # "h", "s", "x", or None
    acc_op: list[Operation | None] = [None] * n_phys
    q_stack: list[list[int]] = [[] for _ in range(n_phys)]

    def _get_h_ops(q: int) -> tuple[Operation, ...]:
        cached = h_ops_by_q[q]
        if cached is None:
            q_tup = (q,)
            cached = tuple(Operation(gname, q_tup, gparams) for gname, gparams in spec_h)
            h_ops_by_q[q] = cached
        return cached

    def _get_s_ops(q: int) -> tuple[Operation, ...]:
        cached = s_ops_by_q[q]
        if cached is None:
            q_tup = (q,)
            cached = tuple(Operation(gname, q_tup, gparams) for gname, gparams in spec_s)
            s_ops_by_q[q] = cached
        return cached

    def _get_x_ops(q: int) -> tuple[Operation, ...]:
        cached = x_ops_by_q[q]
        if cached is None:
            q_tup = (q,)
            cached = tuple(Operation(gname, q_tup, gparams) for gname, gparams in spec_x)
            x_ops_by_q[q] = cached
        return cached

    def _push_raw(op_e: Operation) -> None:
        if fuse:
            idx = len(ops_out)
            ops_out.append(op_e)
            for q in op_e.qubits:
                q_stack[q].append(idx)
        else:
            ops_out.append(op_e)

    def _push_raw_seq(seq: tuple[Operation, ...], q: int) -> None:
        if fuse:
            st = q_stack[q]
            base = len(ops_out)
            ops_out.extend(seq)
            for k in range(len(seq)):
                st.append(base + k)
        else:
            ops_out.extend(seq)

    def _flush_q(q: int) -> None:
        nonlocal phase_const
        m = acc_mat[q]
        if m is None:
            return
        tag = acc_tag[q]
        single = acc_op[q]
        acc_mat[q] = None
        acc_tag[q] = None
        acc_op[q] = None
        if tag == "h":
            _push_raw_seq(_get_h_ops(q), q)
            phase_const += phase_h
            return
        if tag == "s":
            _push_raw_seq(_get_s_ops(q), q)
            phase_const += phase_s
            return
        if tag == "x":
            _push_raw_seq(_get_x_ops(q), q)
            phase_const += phase_x
            return
        if single is not None:
            if not _is_identity_2x2(m):
                _push_raw(single)
            else:
                phase_const += cmath.phase(m[0])
            return
        if _is_identity_2x2(m):
            phase_const += cmath.phase(m[0])
            return
        sx_op = sx_op_by_q[q]
        if sx_op is None and has_sx:
            sx_op = Operation("sx", (q,))
            sx_op_by_q[q] = sx_op
        x_op = x_single_by_q[q]
        if x_op is None and has_x:
            x_op = Operation("x", (q,))
            x_single_by_q[q] = x_op
        tmp: list[Operation] = []
        assert mode_1q is not None
        phase_const += _append_1q_native(tmp, q, m, mode_1q, sx_op=sx_op, x_op=x_op)
        st = q_stack[q]
        base = len(ops_out)
        ops_out.extend(tmp)
        for k in range(len(tmp)):
            st.append(base + k)

    def _flush_all() -> None:
        if not do_fuse_1q:
            return
        for q in range(n_phys):
            if acc_mat[q] is not None:
                _flush_q(q)

    def _emit_h(q: int) -> None:
        nonlocal phase_const
        if do_fuse_1q:
            cur = acc_mat[q]
            if cur is None:
                acc_mat[q] = _MAT_H
                acc_tag[q] = "h"
                acc_op[q] = None
            elif acc_tag[q] == "h":
                acc_mat[q] = None
                acc_tag[q] = None
                acc_op[q] = None
            else:
                acc_mat[q] = _matmul_2x2(_MAT_H, cur)
                acc_tag[q] = None
                acc_op[q] = None
        else:
            ops_out.extend(_get_h_ops(q))
            phase_const += phase_h

    def _emit_s(q: int) -> None:
        nonlocal phase_const
        if do_fuse_1q:
            cur = acc_mat[q]
            if cur is None:
                acc_mat[q] = _MAT_S
                acc_tag[q] = "s"
                acc_op[q] = None
            else:
                acc_mat[q] = _matmul_2x2(_MAT_S, cur)
                acc_tag[q] = None
                acc_op[q] = None
        else:
            ops_out.extend(_get_s_ops(q))
            phase_const += phase_s

    def _emit_x(q: int) -> None:
        nonlocal phase_const
        if do_fuse_1q:
            cur = acc_mat[q]
            if cur is None:
                acc_mat[q] = _MAT_X
                acc_tag[q] = "x"
                acc_op[q] = None
            elif acc_tag[q] == "x":
                acc_mat[q] = None
                acc_tag[q] = None
                acc_op[q] = None
            else:
                acc_mat[q] = _matmul_2x2(_MAT_X, cur)
                acc_tag[q] = None
                acc_op[q] = None
        else:
            ops_out.extend(_get_x_ops(q))
            phase_const += phase_x

    def _emit_1q_const(name: str, angle: float, q: int) -> None:
        nonlocal phase_const
        if do_fuse_1q:
            mat = _rot_1q_matrix(name, angle)
            cur = acc_mat[q]
            if cur is None:
                acc_mat[q] = mat
                acc_tag[q] = None
                acc_op[q] = Operation(name, (q,), (angle,)) if name in bg else None
            else:
                acc_mat[q] = _matmul_2x2(mat, cur)
                acc_tag[q] = None
                acc_op[q] = None
            return
        key = (name, angle, q)
        cached = const_1q_cache.get(key)
        if cached is not None:
            built, ph = cached
            ops_out.extend(built)
            phase_const += ph
            return
        if name in bg or mode_1q is None:
            built = (Operation(name, (q,), (angle,)),)
            ph = 0.0
        else:
            tmp: list[Operation] = []
            ph = _append_1q_native(tmp, q, _rot_1q_matrix(name, angle), mode_1q)
            built = tuple(tmp)
        const_1q_cache[key] = (built, ph)
        ops_out.extend(built)
        phase_const += ph

    def _emit_1q_mat(mat: _Mat2, q: int, native_op: Operation | None = None) -> None:
        nonlocal phase_const
        if do_fuse_1q:
            cur = acc_mat[q]
            if cur is None:
                acc_mat[q] = mat
                acc_tag[q] = None
                acc_op[q] = native_op
            else:
                acc_mat[q] = _matmul_2x2(mat, cur)
                acc_tag[q] = None
                acc_op[q] = None
            return
        if native_op is not None:
            ops_out.append(native_op)
            return
        sx_op = sx_op_by_q[q]
        if sx_op is None and has_sx:
            sx_op = Operation("sx", (q,))
            sx_op_by_q[q] = sx_op
        x_op = x_single_by_q[q]
        if x_op is None and has_x:
            x_op = Operation("x", (q,))
            x_single_by_q[q] = x_op
        assert mode_1q is not None
        phase_const += _append_1q_native(ops_out, q, mat, mode_1q, sx_op=sx_op, x_op=x_op)  # type: ignore[arg-type]

    def _emit_1q_symbolic(name: str, params: tuple[Any, ...], q0: int) -> bool:
        nonlocal phase_const
        if do_fuse_1q:
            _flush_q(q0)
        q_tup = (q0,)
        if name in bg:
            if fuse and name in ("rz", "rx", "ry") and q_stack[q0]:
                prev_idx = q_stack[q0][-1]
                prev = ops_out[prev_idx]
                if prev is not None and prev.name == name and prev.qubits == q_tup:
                    merged = prev.params[0] + params[0]
                    if not merged.parameters:
                        ang, w = _wrap_angle_2pi(_eval_const_param(merged))
                        if abs(ang) < 1e-12:
                            ops_out[prev_idx] = None
                            q_stack[q0].pop()
                            phase_const += w
                            return True
                    ops_out[prev_idx] = Operation(name, q_tup, (merged,))
                    return True
            _push_raw(Operation(name, q_tup, params))
            return True
        if name in {"p", "rz"}:
            if "rz" in bg:
                _push_raw(Operation("rz", q_tup, (params[0],)))
                if name == "p":
                    _add_phase_expr(params[0] * 0.5)
                return True
            if "rx" in bg and "ry" in bg:
                _push_raw(Operation("rx", q_tup, (_EXPR_NEG_HALF_PI,)))
                _push_raw(Operation("ry", q_tup, (params[0],)))
                _push_raw(Operation("rx", q_tup, (_EXPR_HALF_PI,)))
                if name == "p":
                    _add_phase_expr(params[0] * 0.5)
                return True
            if "u" in bg or "u3" in bg:
                u_name = "u" if "u" in bg else "u3"
                _push_raw(Operation(u_name, q_tup, (_EXPR_ZERO, _EXPR_ZERO, params[0])))
                if name == "rz":
                    _add_phase_expr(params[0] * -0.5)
                return True
            return False
        if name == "u":
            theta_e, phi_e, lam_e = params
            _emit_1q_symbolic("rz", (lam_e,), q0)
            _emit_1q_symbolic("ry", (theta_e,), q0)
            _emit_1q_symbolic("rz", (phi_e,), q0)
            _add_phase_expr((phi_e + lam_e) * 0.5)
            return True
        if name == "ry":
            if "sx" in bg and "rz" in bg:
                _push_raw(Operation("sx", q_tup))
                _push_raw(Operation("rz", q_tup, (params[0] + _PI,)))
                _push_raw(Operation("sx", q_tup))
                _push_raw(Operation("rz", q_tup, (_EXPR_PI,)))
                phase_const += _HALF_PI
                return True
            if "rx" in bg and "rz" in bg:
                _push_raw(Operation("rz", q_tup, (_EXPR_NEG_HALF_PI,)))
                _push_raw(Operation("rx", q_tup, (params[0],)))
                _push_raw(Operation("rz", q_tup, (_EXPR_HALF_PI,)))
                return True
            if "h" in bg and "rz" in bg:
                _push_raw(Operation("rz", q_tup, (_EXPR_NEG_HALF_PI,)))
                _push_raw(Operation("h", q_tup))
                _push_raw(Operation("rz", q_tup, (params[0],)))
                _push_raw(Operation("h", q_tup))
                _push_raw(Operation("rz", q_tup, (_EXPR_HALF_PI,)))
                return True
            if "u" in bg or "u3" in bg:
                u_name = "u" if "u" in bg else "u3"
                _push_raw(Operation(u_name, q_tup, (params[0], _EXPR_ZERO, _EXPR_ZERO)))
                return True
            return False
        if name == "rx":
            if "sx" in bg and "rz" in bg:
                _push_raw(Operation("rz", q_tup, (_EXPR_HALF_PI,)))
                _push_raw(Operation("sx", q_tup))
                _push_raw(Operation("rz", q_tup, (params[0] + _PI,)))
                _push_raw(Operation("sx", q_tup))
                _push_raw(Operation("rz", q_tup, (_EXPR_HALF_PI,)))
                phase_const += _HALF_PI
                return True
            if "ry" in bg and "rz" in bg:
                _push_raw(Operation("rz", q_tup, (_EXPR_HALF_PI,)))
                _push_raw(Operation("ry", q_tup, (params[0],)))
                _push_raw(Operation("rz", q_tup, (_EXPR_NEG_HALF_PI,)))
                return True
            if "h" in bg and "rz" in bg:
                _push_raw(Operation("h", q_tup))
                _push_raw(Operation("rz", q_tup, (params[0],)))
                _push_raw(Operation("h", q_tup))
                return True
            if "u" in bg or "u3" in bg:
                u_name = "u" if "u" in bg else "u3"
                _push_raw(Operation(u_name, q_tup, (params[0], _EXPR_NEG_HALF_PI, _EXPR_HALF_PI)))
                return True
            return False
        return False

    def _emit_param_1q(name: str, param: Any, q: int) -> None:
        nonlocal phase_const
        if param.parameters:
            if not _emit_1q_symbolic(name, (param,), q):
                _push_raw(Operation(name, (q,), (param,)))
        else:
            ang = _eval_const_param(param)
            if do_fuse_1q:
                _emit_1q_mat(
                    _rot_1q_matrix(name, ang),
                    q,
                    Operation(name, (q,), (param,)) if name in bg else None,
                )
            elif name in bg:
                ops_out.append(Operation(name, (q,), (param,)))
            elif mode_1q is not None:
                phase_const += _append_1q_native(ops_out, q, _rot_1q_matrix(name, ang), mode_1q)  # type: ignore[arg-type]
            else:
                ops_out.append(Operation(name, (q,), (param,)))

    def _emit_native_2q(op_2q: Operation) -> None:
        nonlocal phase_const
        if not fuse:
            ops_out.append(op_2q)
            return
        q0, q1 = op_2q.qubits
        if do_fuse_1q:
            _flush_q(q0)
            _flush_q(q1)
        st0 = q_stack[q0]
        st1 = q_stack[q1]
        if st0 and st1 and st0[-1] == st1[-1]:
            prev_idx = st0[-1]
            prev = ops_out[prev_idx]
            name = op_2q.name
            if prev is not None and prev.name == name:
                if name == "cx" and prev.qubits == (q0, q1):
                    ops_out[prev_idx] = None
                    st0.pop()
                    st1.pop()
                    return
                if name in ("cz", "swap"):
                    ops_out[prev_idx] = None
                    st0.pop()
                    st1.pop()
                    return
                if name in ("rzz", "rxx", "ryy"):
                    merged = prev.params[0] + op_2q.params[0]
                    if not merged.parameters:
                        ang, w = _wrap_angle_2pi(_eval_const_param(merged))
                        phase_const += w
                        if abs(ang) < 1e-12:
                            ops_out[prev_idx] = None
                            st0.pop()
                            st1.pop()
                            return
                        ops_out[prev_idx] = Operation(name, prev.qubits, (ang,))
                        return
                    ops_out[prev_idx] = Operation(name, prev.qubits, (merged,))
                    return
        _push_raw(op_2q)

    def _get_cz(c: int, t: int) -> Operation:
        key = (c, t)
        op_cz = cz_cache.get(key)
        if op_cz is None:
            op_cz = Operation("cz", key)
            cz_cache[key] = op_cz
        return op_cz

    def _get_cx(c: int, t: int) -> Operation:
        key = (c, t)
        op_cx = cx_cache.get(key)
        if op_cx is None:
            op_cx = Operation("cx", key)
            cx_cache[key] = op_cx
        return op_cx

    def _emit_cx(c: int, t: int) -> None:
        nonlocal phase_const
        if has_cx:
            _emit_native_2q(_get_cx(c, t))
            return
        if has_cz:
            _emit_h(t)
            _emit_native_2q(_get_cz(c, t))
            _emit_h(t)
            return
        if has_rzz:
            _emit_h(t)
            key = (c, t)
            op_rzz = rzz_half_pi_cache.get(key)
            if op_rzz is None:
                op_rzz = Operation("rzz", key, (_EXPR_HALF_PI,))
                rzz_half_pi_cache[key] = op_rzz
            _emit_native_2q(op_rzz)
            _emit_1q_const("rz", -_HALF_PI, c)
            _emit_1q_const("rz", -_HALF_PI, t)
            _emit_h(t)
            phase_const -= _QUARTER_PI
            return
        if has_rxx:
            _emit_1q_const("ry", _HALF_PI, c)
            key = (c, t)
            op_rxx = rxx_half_pi_cache.get(key)
            if op_rxx is None:
                op_rxx = Operation("rxx", key, (_EXPR_HALF_PI,))
                rxx_half_pi_cache[key] = op_rxx
            _emit_native_2q(op_rxx)
            _emit_1q_const("rx", -_HALF_PI, c)
            _emit_1q_const("rx", -_HALF_PI, t)
            _emit_1q_const("ry", -_HALF_PI, c)
            phase_const -= _QUARTER_PI
            return
        if has_ecr:
            _emit_1q_const("rz", -_HALF_PI, c)
            _emit_1q_const("rx", -_HALF_PI, t)
            _emit_native_2q(Operation("unitary", (c, t), matrix=_ECR_MATRIX_TUPLE))
            _emit_x(c)
            phase_const -= _QUARTER_PI
            return
        if has_iswap:
            _emit_1q_const("rz", -_HALF_PI, c)
            _emit_1q_const("rx", _HALF_PI, t)
            _emit_1q_const("rz", _HALF_PI, t)
            key = (c, t)
            op_isw = iswap_cache.get(key)
            if op_isw is None:
                op_isw = Operation("iswap", key)
                iswap_cache[key] = op_isw
            _emit_native_2q(op_isw)
            _emit_1q_const("rx", _HALF_PI, c)
            _emit_native_2q(op_isw)
            _emit_1q_const("rz", _HALF_PI, t)
            phase_const += _QUARTER_PI
            return
        _emit_native_2q(_get_cx(c, t))

    def _emit_rzz(theta: Any, c: int, t: int) -> None:
        if has_rzz:
            _emit_native_2q(Operation("rzz", (c, t), (theta,)))
            return
        _emit_cx(c, t)
        _emit_param_1q("rz", theta, t)
        _emit_cx(c, t)

    def _emit_rxx(theta: Any, c: int, t: int) -> None:
        if has_rxx:
            _emit_native_2q(Operation("rxx", (c, t), (theta,)))
            return
        _emit_h(c)
        _emit_h(t)
        _emit_cx(c, t)
        _emit_param_1q("rz", theta, t)
        _emit_cx(c, t)
        _emit_h(c)
        _emit_h(t)

    def _emit_ryy(theta: Any, c: int, t: int) -> None:
        if "ryy" in bg:
            _emit_native_2q(Operation("ryy", (c, t), (theta,)))
            return
        _emit_1q_const("rx", _HALF_PI, c)
        _emit_1q_const("rx", _HALF_PI, t)
        _emit_cx(c, t)
        _emit_param_1q("rz", theta, t)
        _emit_cx(c, t)
        _emit_1q_const("rx", -_HALF_PI, c)
        _emit_1q_const("rx", -_HALF_PI, t)

    for op in operations:
        name = op.name
        if op.blocks:
            _flush_all()
            if fuse:
                for q in range(n_phys):
                    q_stack[q].clear()
            lowered_blocks = tuple(_lower_to_basis(b, target) for b in op.blocks)
            _push_raw(
                Operation(
                    op.name,
                    op.qubits,
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    lowered_blocks,
                )
            )
            continue
        if name in CHANNEL_GATES or name in _PASS_THROUGH_NON_BLOCK or op.kraus is not None:
            if fuse:
                if op.condition is not None or not op.qubits:
                    _flush_all()
                    for q in range(n_phys):
                        q_stack[q].clear()
                else:
                    for q in op.qubits:
                        if do_fuse_1q:
                            _flush_q(q)
                        q_stack[q].clear()
            _push_raw(op)
            continue
        if name == "id":
            continue
        if name in bg:
            nq = len(op.qubits)
            if nq == 1:
                q0 = op.qubits[0]
                if not any(p.parameters for p in op.params):
                    if do_fuse_1q:
                        mat = _gate_1q_matrix_tuple(op)
                        if mat is not None:
                            _emit_1q_mat(mat, q0, op)
                            continue
                    elif fuse and name in ("h", "x", "y", "z") and q_stack[q0]:
                        prev_idx = q_stack[q0][-1]
                        prev = ops_out[prev_idx]
                        if prev is not None and prev.name == name and prev.qubits == (q0,):
                            ops_out[prev_idx] = None
                            q_stack[q0].pop()
                            continue
                    _push_raw(op)
                    continue
                _emit_1q_symbolic(name, op.params, q0)
                continue
            if nq == 2:
                _emit_native_2q(op)
                continue
            if fuse:
                for q in op.qubits:
                    if do_fuse_1q:
                        _flush_q(q)
                    q_stack[q].clear()
            _push_raw(op)
            continue
        if name == "swap":
            a, b = op.qubits
            _emit_cx(a, b)
            _emit_cx(b, a)
            _emit_cx(a, b)
            continue
        if name == "cx":
            _emit_cx(op.qubits[0], op.qubits[1])
            continue
        if name == "cz":
            c, t = op.qubits
            _emit_h(t)
            _emit_cx(c, t)
            _emit_h(t)
            continue
        if name == "iswap":
            a, b = op.qubits
            _emit_s(a)
            _emit_s(b)
            _emit_h(a)
            _emit_cx(a, b)
            _emit_cx(b, a)
            _emit_h(b)
            continue
        if name == "cy":
            c, t = op.qubits
            _emit_1q_const("rz", -_HALF_PI, t)
            _emit_cx(c, t)
            _emit_1q_const("rz", _HALF_PI, t)
            continue
        if name == "ch":
            c, t = op.qubits
            _emit_1q_const("ry", _QUARTER_PI, t)
            _emit_cx(c, t)
            _emit_1q_const("ry", -_QUARTER_PI, t)
            continue
        if name == "rzz":
            _emit_rzz(op.params[0], op.qubits[0], op.qubits[1])
            continue
        if name == "rxx":
            _emit_rxx(op.params[0], op.qubits[0], op.qubits[1])
            continue
        if name == "ryy":
            _emit_ryy(op.params[0], op.qubits[0], op.qubits[1])
            continue
        if name == "crz":
            c, t = op.qubits
            half = op.params[0] * 0.5
            _emit_param_1q("rz", half, t)
            _emit_cx(c, t)
            _emit_param_1q("rz", -half, t)
            _emit_cx(c, t)
            continue
        if name == "cp":
            c, t = op.qubits
            half = op.params[0] * 0.5
            _emit_param_1q("rz", half, c)
            _emit_param_1q("rz", half, t)
            _emit_cx(c, t)
            _emit_param_1q("rz", -half, t)
            _emit_cx(c, t)
            if op.params[0].parameters:
                _add_phase_expr(op.params[0] * 0.25)
            else:
                phase_const += 0.25 * _eval_const_param(op.params[0])
            continue
        if name == "cry":
            c, t = op.qubits
            half = op.params[0] * 0.5
            _emit_param_1q("ry", half, t)
            _emit_cx(c, t)
            _emit_param_1q("ry", -half, t)
            _emit_cx(c, t)
            continue
        if name == "crx":
            c, t = op.qubits
            half = op.params[0] * 0.5
            _emit_1q_const("rz", _HALF_PI, t)
            _emit_param_1q("ry", half, t)
            _emit_cx(c, t)
            _emit_param_1q("ry", -half, t)
            _emit_cx(c, t)
            _emit_1q_const("rz", -_HALF_PI, t)
            continue
        if name == "unitary" and len(op.qubits) == 2 and op.matrix is not None:
            if has_ecr and _is_ecr_unitary(op):
                _emit_native_2q(op)
                continue
            a, b = op.qubits
            kak = kak_decompose(np.asarray(op.matrix, dtype=np.complex128))
            phase_const += kak.global_phase
            cx_c, cy_c, cz_c = kak.coordinates
            a1, b1 = kak.left_single
            a2, b2 = kak.right_single
            if mode_1q is not None:
                _emit_1q_mat(
                    (complex(a2[0, 0]), complex(a2[0, 1]), complex(a2[1, 0]), complex(a2[1, 1])), a
                )
                _emit_1q_mat(
                    (complex(b2[0, 0]), complex(b2[0, 1]), complex(b2[1, 0]), complex(b2[1, 1])), b
                )
            else:
                _push_raw(Operation("unitary", (a,), matrix=a2))
                _push_raw(Operation("unitary", (b,), matrix=b2))
            if abs(cx_c) > 1e-12:
                _emit_rxx(expression(-2.0 * cx_c), a, b)
            if abs(cy_c) > 1e-12:
                _emit_ryy(expression(-2.0 * cy_c), a, b)
            if abs(cz_c) > 1e-12:
                _emit_rzz(expression(-2.0 * cz_c), a, b)
            if mode_1q is not None:
                _emit_1q_mat(
                    (complex(a1[0, 0]), complex(a1[0, 1]), complex(a1[1, 0]), complex(a1[1, 1])), a
                )
                _emit_1q_mat(
                    (complex(b1[0, 0]), complex(b1[0, 1]), complex(b1[1, 0]), complex(b1[1, 1])), b
                )
            else:
                _push_raw(Operation("unitary", (a,), matrix=a1))
                _push_raw(Operation("unitary", (b,), matrix=b1))
            continue
        if len(op.qubits) == 1 and mode_1q is not None:
            has_symbolic = any(p.parameters for p in op.params)
            q0 = op.qubits[0]
            if has_symbolic:
                if _emit_1q_symbolic(name, op.params, q0):
                    continue
            else:
                if name == "h":
                    _emit_h(q0)
                    continue
                if name == "s":
                    _emit_s(q0)
                    continue
                if name == "x":
                    _emit_x(q0)
                    continue
                mat = _gate_1q_matrix_tuple(op)
                if mat is not None:
                    _emit_1q_mat(mat, q0)
                    continue
        if fuse:
            for q in op.qubits:
                if do_fuse_1q:
                    _flush_q(q)
                q_stack[q].clear()
        _push_raw(op)

    _flush_all()
    phase_rem = math.remainder(phase_const, _TWO_PI)
    if abs(phase_rem) < 1e-15:
        phase_rem = 0.0
    phase_delta: Any = (phase_expr + phase_rem) if phase_expr is not None else phase_rem
    if fuse:
        return [op for op in ops_out if op is not None], phase_delta
    return ops_out, phase_delta  # type: ignore[return-value]


def _lower_to_basis(circuit: Circuit, target: BackendTarget) -> Circuit:
    """Lower standard OpenQML IR gates (symbolic or numeric) into target.basis_gates."""
    ops_out, phase_delta = _lower_ops_to_basis(circuit.operations, target, fuse=False)
    gp = circuit.global_phase + phase_delta if phase_delta != 0.0 else circuit.global_phase
    out = Circuit(
        target.num_qubits,
        operations=tuple(ops_out),
        num_clbits=circuit.num_clbits,
        global_phase=gp,
    )
    _validate_basis_gates(out, target)
    return out


def _validate_basis_gates(circuit: Circuit, target: BackendTarget) -> None:
    """Ensure every non-directive, non-channel gate in circuit belongs to target.basis_gates."""
    bg = target.basis_gates
    has_ecr = "ecr" in bg
    for op in circuit.operations:
        if op.blocks:
            for blk in op.blocks:
                _validate_basis_gates(blk, target)
        name = op.name
        if (
            name in bg
            or name in _DIRECTIVE_OPS
            or name in CHANNEL_GATES
            or op.kraus is not None
            or (has_ecr and _is_ecr_unitary(op))
        ):
            continue
        raise ValidationError(
            f"Lowered circuit emitted gate {name!r} outside target basis_gates {sorted(bg)}."
        )


@dataclass(frozen=True)
class _RoutingDAG:
    """Flat-array DAG representation shared across multi-trial SABRE routing runs."""

    ops: tuple[Operation, ...]
    n_ops: int
    base_in_deg: list[int]
    succ: list[list[int]]
    op_kind: list[int]  # 0: 1Q/0Q/barrier, 1: 2Q routable, 2: control-flow block
    op_q0: list[int]
    op_q1: list[int]
    initial_ready: list[int]
    has_2q: bool


def _build_routing_dag(circuit: Circuit) -> _RoutingDAG:
    ops = tuple(circuit.operations)
    n_ops = len(ops)
    n_log = circuit.num_qubits
    base_in_deg = [0] * n_ops
    succ: list[list[int]] = [[] for _ in range(n_ops)]
    op_kind = [0] * n_ops
    op_q0 = [-1] * n_ops
    op_q1 = [-1] * n_ops
    last_q = [-1] * n_log
    last_c = -1
    has_2q = False

    for i, op in enumerate(ops):
        if op.blocks:
            op_kind[i] = 2
            preds: set[int] = set()
            for q in range(n_log):
                p = last_q[q]
                if p >= 0:
                    preds.add(p)
                last_q[q] = i
            if last_c >= 0:
                preds.add(last_c)
            last_c = i
            base_in_deg[i] = len(preds)
            for p in preds:
                succ[p].append(i)
            continue

        qubits = op.qubits
        nq = len(qubits)
        name = op.name
        if nq > 2 and name != "barrier":
            raise ValidationError(f"Routing expects <= 2-qubit gates, got {name} on {qubits}.")
        is_2q = nq == 2 and name != "barrier"
        if is_2q:
            op_kind[i] = 1
            op_q0[i] = qubits[0]
            op_q1[i] = qubits[1]
            has_2q = True

        is_classical = bool(op.clbits) or op.condition is not None or name in _CLASSICAL_SERIAL_OPS

        if nq == 1 and not is_classical:
            q0 = qubits[0]
            p = last_q[q0]
            if p >= 0:
                base_in_deg[i] = 1
                succ[p].append(i)
            last_q[q0] = i
            continue

        if nq == 2 and not is_classical:
            q0, q1 = qubits
            p0 = last_q[q0]
            p1 = last_q[q1]
            if p0 >= 0 and p1 >= 0:
                if p0 == p1:
                    base_in_deg[i] = 1
                    succ[p0].append(i)
                else:
                    base_in_deg[i] = 2
                    succ[p0].append(i)
                    succ[p1].append(i)
            elif p0 >= 0:
                base_in_deg[i] = 1
                succ[p0].append(i)
            elif p1 >= 0:
                base_in_deg[i] = 1
                succ[p1].append(i)
            last_q[q0] = i
            last_q[q1] = i
            continue

        preds_gen: set[int] = set()
        for q in qubits:
            p = last_q[q]
            if p >= 0:
                preds_gen.add(p)
            last_q[q] = i
        if is_classical:
            if last_c >= 0:
                preds_gen.add(last_c)
            last_c = i
        base_in_deg[i] = len(preds_gen)
        for p in preds_gen:
            succ[p].append(i)

    initial_ready = [i for i in range(n_ops) if base_in_deg[i] == 0]
    return _RoutingDAG(
        ops=ops,
        n_ops=n_ops,
        base_in_deg=base_in_deg,
        succ=succ,
        op_kind=op_kind,
        op_q0=op_q0,
        op_q1=op_q1,
        initial_ready=initial_ready,
        has_2q=has_2q,
    )


def _lightsabre_route_dag(
    dag: _RoutingDAG,
    circuit: Circuit,
    target: BackendTarget,
    *,
    lookahead_size: int = 20,
    lookahead_weight: float = 0.5,
    decay_delta: float = 0.001,
    seed: int = 0,
    max_swaps: int | None = None,
) -> tuple[Circuit | None, dict[int, int], dict[int, int], int]:
    """Incremental front-layer & extended-set LightSABRE router on a prebuilt flat-array DAG.

    Returns (None, {}, {}, swap_count) if `max_swaps` is exceeded (early abort for losing trials).
    """
    n_log = circuit.num_qubits
    n_phys = target.num_qubits
    if n_log > n_phys:
        raise ValidationError(f"Circuit has {n_log} qubits, exceeding target capacity {n_phys}.")

    topo = target._get_topology()
    adj_lists = topo.adj_lists
    adj_sets = topo.adj_sets
    adj_edges = topo.adj_edges
    dist_rows = (
        target._get_dist_rows(error_weight=0.25) if target.edge_errors else topo.dist_hop_rows
    )
    components = topo.components

    usable_pool = (
        components[0]
        if (dag.has_2q and components and len(components[0]) >= n_log)
        else tuple(range(n_phys))
    )

    if seed == 0:
        l2p = list(usable_pool[:n_log])
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(usable_pool)[:n_log]
        l2p = [int(x) for x in perm]

    p2l = [-1] * n_phys
    for lq, pq in enumerate(l2p):
        p2l[pq] = lq
    initial_layout = {i: l2p[i] for i in range(n_log)}

    if dag.has_2q and len(components) > 1:
        op_kind = dag.op_kind
        op_q0 = dag.op_q0
        op_q1 = dag.op_q1
        for i in range(dag.n_ops):
            if op_kind[i] == 1:
                pu_chk = l2p[op_q0[i]]
                pv_chk = l2p[op_q1[i]]
                if not math.isfinite(dist_rows[pu_chk][pv_chk]):
                    raise ValidationError(
                        f"Target coupling graph has no path between physical qubits "
                        f"{pu_chk} and {pv_chk}."
                    )

    swap_count = 0

    def _remap_block(block: Circuit) -> Circuit:
        nonlocal swap_count
        mapped_ops: list[Operation] = []
        for bop in block.operations:
            wires = tuple(l2p[q] for q in bop.qubits)
            if bop.blocks:
                mapped_ops.append(
                    replace(bop, qubits=wires, blocks=tuple(_remap_block(sb) for sb in bop.blocks))
                )
                continue
            if bop.name != "barrier" and len(wires) > 2:
                raise ValidationError(
                    f"Routing expects at most two qubits in a block gate, got {bop.name}."
                )
            if bop.name != "barrier" and len(wires) == 2 and wires[1] not in adj_sets[wires[0]]:
                current, target_wire = wires
                if not math.isfinite(dist_rows[current][target_wire]):
                    raise ValidationError(
                        f"Control-flow gate {bop.name} has no route between wires {wires}."
                    )
                chain: list[Operation] = []
                while target_wire not in adj_sets[current]:
                    neighbor = min(
                        adj_lists[current], key=lambda wire: (dist_rows[wire][target_wire], wire)
                    )
                    chain.append(Operation("swap", (current, neighbor)))
                    current = neighbor
                mapped_ops.extend(chain)
                mapped_ops.append(replace(bop, qubits=(current, target_wire)))
                mapped_ops.extend(reversed(chain))
                swap_count += 2 * len(chain)
                continue
            mapped_ops.append(replace(bop, qubits=wires))
        return Circuit(
            n_phys,
            operations=tuple(mapped_ops),
            num_clbits=block.num_clbits,
            global_phase=block.global_phase,
        )

    ops = dag.ops
    succ = dag.succ
    op_kind = dag.op_kind
    op_q0 = dag.op_q0
    op_q1 = dag.op_q1
    in_deg = dag.base_in_deg.copy()

    events: list[tuple[int, int, int]] = []
    special_ops: dict[int, Operation] = {}
    ready_q = deque(dag.initial_ready)
    front_2q: list[int] = []

    def _flush_ready() -> None:
        while ready_q:
            nid = ready_q.popleft()
            kind = op_kind[nid]
            if kind == 1:
                pu = l2p[op_q0[nid]]
                pv = l2p[op_q1[nid]]
                if pv in adj_sets[pu]:
                    events.append((nid, pu, pv))
                    for s_id in succ[nid]:
                        in_deg[s_id] -= 1
                        if in_deg[s_id] == 0:
                            ready_q.append(s_id)
                else:
                    front_2q.append(nid)
            elif kind == 0:
                op = ops[nid]
                qubits = op.qubits
                nq = len(qubits)
                if nq == 1:
                    events.append((nid, l2p[qubits[0]], -1))
                elif nq == 0:
                    events.append((nid, -1, -1))
                else:
                    ev_idx = len(events)
                    special_ops[ev_idx] = Operation(
                        op.name,
                        tuple(l2p[q] for q in qubits),
                        op.params,
                        op.clbits,
                        op.matrix,
                        op.kraus,
                        op.condition,
                        op.blocks,
                    )
                    events.append((nid, -2, -2))
                for s_id in succ[nid]:
                    in_deg[s_id] -= 1
                    if in_deg[s_id] == 0:
                        ready_q.append(s_id)
            else:
                op = ops[nid]
                ev_idx = len(events)
                special_ops[ev_idx] = Operation(
                    op.name,
                    tuple(l2p[q] for q in op.qubits),
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    tuple(_remap_block(b) for b in op.blocks),
                )
                events.append((nid, -2, -2))
                for s_id in succ[nid]:
                    in_deg[s_id] -= 1
                    if in_deg[s_id] == 0:
                        ready_q.append(s_id)

    _flush_ready()

    decay = [1.0] * n_phys
    stagnant = 0
    max_stagnant = max(10, 4 * n_phys)
    decay_reset_counter = 0

    front_partner = [-1] * n_phys
    front_touched: list[int] = []
    ext_partners: list[list[int]] = [[] for _ in range(n_phys)]
    ext_touched: list[int] = []
    ext_logical: list[tuple[int, int]] = []
    visited_ext_stamp = [0] * dag.n_ops
    ext_stamp = 0
    seen_edge_stamp = [0] * topo.num_edges
    edge_stamp = 0
    front_changed = True
    base_front_sum = 0.0
    base_ext_sum = 0.0
    inv_n_front = 1.0
    inv_n_ext = 0.0

    def _rebuild_ext_logical() -> None:
        nonlocal ext_stamp
        ext_logical.clear()
        if lookahead_size <= 0:
            return
        ext_stamp += 1
        st = ext_stamp
        bfs: deque[int] = deque()
        for nid in front_2q:
            visited_ext_stamp[nid] = st
            for s_id in succ[nid]:
                if visited_ext_stamp[s_id] != st:
                    visited_ext_stamp[s_id] = st
                    bfs.append(s_id)
        while bfs and len(ext_logical) < lookahead_size:
            cur = bfs.popleft()
            if op_kind[cur] == 1:
                ext_logical.append((op_q0[cur], op_q1[cur]))
                if len(ext_logical) >= lookahead_size:
                    break
            elif op_kind[cur] == 2:
                continue
            for s_id in succ[cur]:
                if visited_ext_stamp[s_id] != st:
                    visited_ext_stamp[s_id] = st
                    bfs.append(s_id)

    while front_2q:
        if max_swaps is not None and swap_count >= max_swaps:
            return None, {}, {}, swap_count

        if front_changed:
            for p in front_touched:
                front_partner[p] = -1
            front_touched.clear()
            base_front_sum = 0.0
            for nid in front_2q:
                pu = l2p[op_q0[nid]]
                pv = l2p[op_q1[nid]]
                d_uv = dist_rows[pu][pv]
                if not math.isfinite(d_uv):
                    raise ValidationError(
                        f"Target coupling graph has no path between physical qubits {pu} and {pv}."
                    )
                base_front_sum += d_uv
                front_partner[pu] = pv
                front_partner[pv] = pu
                front_touched.append(pu)
                front_touched.append(pv)
            inv_n_front = 1.0 / len(front_2q)
            _rebuild_ext_logical()
            front_changed = False

        for p in ext_touched:
            ext_partners[p].clear()
        ext_touched.clear()
        base_ext_sum = 0.0
        n_ext_finite = 0
        for lu, lv in ext_logical:
            pu = l2p[lu]
            pv = l2p[lv]
            d_uv = dist_rows[pu][pv]
            if math.isfinite(d_uv):
                base_ext_sum += d_uv
                n_ext_finite += 1
                ep_u = ext_partners[pu]
                if not ep_u:
                    ext_touched.append(pu)
                ep_u.append(pv)
                ep_v = ext_partners[pv]
                if not ep_v:
                    ext_touched.append(pv)
                ep_v.append(pu)
        inv_n_ext = (lookahead_weight / n_ext_finite) if n_ext_finite > 0 else 0.0

        if stagnant >= max_stagnant:
            best_nid = min(
                front_2q,
                key=lambda nid: dist_rows[l2p[op_q0[nid]]][l2p[op_q1[nid]]],
            )
            pu = l2p[op_q0[best_nid]]
            pv = l2p[op_q1[best_nid]]
            best_nbr = min(adj_lists[pu], key=lambda w: dist_rows[w][pv])
            p1, p2 = (pu, best_nbr) if pu < best_nbr else (best_nbr, pu)
            stagnant = 0
            decay = [1.0] * n_phys
            decay_reset_counter = 0
            o1_rv = front_partner[p1]
            o2_rv = front_partner[p2]
            best_df = 0.0
            if o1_rv >= 0 and o1_rv != p2:
                best_df += dist_rows[p2][o1_rv] - dist_rows[p1][o1_rv]
            if o2_rv >= 0 and o2_rv != p1:
                best_df += dist_rows[p1][o2_rv] - dist_rows[p2][o2_rv]
            base_front_sum += best_df
        else:
            edge_stamp += 1
            cur_es = edge_stamp
            best_score = float("inf")
            best_p1 = -1
            best_p2 = -1
            best_df = 0.0

            for p in front_touched:
                for e1, e2, eid in adj_edges[p]:
                    if seen_edge_stamp[eid] == cur_es:
                        continue
                    seen_edge_stamp[eid] = cur_es

                    row_e1 = dist_rows[e1]
                    row_e2 = dist_rows[e2]
                    df = 0.0
                    o1 = front_partner[e1]
                    if o1 >= 0 and o1 != e2:
                        df += row_e2[o1] - row_e1[o1]
                    o2 = front_partner[e2]
                    if o2 >= 0 and o2 != e1:
                        df += row_e1[o2] - row_e2[o2]

                    if n_ext_finite > 0:
                        de = 0.0
                        ep1 = ext_partners[e1]
                        if ep1:
                            for ox in ep1:
                                if ox != e2:
                                    de += row_e2[ox] - row_e1[ox]
                        ep2 = ext_partners[e2]
                        if ep2:
                            for ox in ep2:
                                if ox != e1:
                                    de += row_e1[ox] - row_e2[ox]
                        h_val = (base_front_sum + df) * inv_n_front + (
                            base_ext_sum + de
                        ) * inv_n_ext
                    else:
                        h_val = (base_front_sum + df) * inv_n_front

                    d1 = decay[e1]
                    d2 = decay[e2]
                    score = (d1 if d1 >= d2 else d2) * h_val
                    if score < best_score or (
                        score == best_score and (e1 < best_p1 or (e1 == best_p1 and e2 < best_p2))
                    ):
                        best_score = score
                        best_p1 = e1
                        best_p2 = e2
                        best_df = df

            p1, p2 = best_p1, best_p2
            base_front_sum += best_df

        events.append((-1, p1, p2))
        swap_count += 1
        decay_reset_counter += 1
        if decay_reset_counter >= 5:
            decay = [1.0] * n_phys
            decay_reset_counter = 0
        else:
            decay[p1] += decay_delta
            decay[p2] += decay_delta

        l1 = p2l[p1]
        l2 = p2l[p2]
        p2l[p1] = l2
        p2l[p2] = l1
        if l1 >= 0:
            l2p[l1] = p2
        if l2 >= 0:
            l2p[l2] = p1

        o1 = front_partner[p1]
        o2 = front_partner[p2]
        if o1 >= 0 or o2 >= 0:
            became_exec = (o1 >= 0 and o1 != p2 and o1 in adj_sets[p2]) or (
                o2 >= 0 and o2 != p1 and o2 in adj_sets[p1]
            )
            if became_exec:
                remaining: list[int] = []
                for nid in front_2q:
                    pu = l2p[op_q0[nid]]
                    pv = l2p[op_q1[nid]]
                    if pv in adj_sets[pu]:
                        events.append((nid, pu, pv))
                        for s_id in succ[nid]:
                            in_deg[s_id] -= 1
                            if in_deg[s_id] == 0:
                                ready_q.append(s_id)
                    else:
                        remaining.append(nid)
                front_2q = remaining
                _flush_ready()
                stagnant = 0
                front_changed = True
            else:
                if o1 != p2:
                    front_partner[p1] = o2
                    front_partner[p2] = o1
                    if o1 >= 0:
                        front_partner[o1] = p2
                    if o2 >= 0:
                        front_partner[o2] = p1
                    if (o1 >= 0) != (o2 >= 0):
                        if o1 >= 0:
                            front_touched.remove(p1)
                            front_touched.append(p2)
                        else:
                            front_touched.remove(p2)
                            front_touched.append(p1)
                stagnant += 1
        else:
            stagnant += 1

    swap_op_cache: dict[tuple[int, int], Operation] = {}
    routed_ops: list[Operation] = []
    for ev_idx, (nid, p0, p1) in enumerate(events):
        if nid == -1:
            key = (p0, p1)
            sop = swap_op_cache.get(key)
            if sop is None:
                sop = Operation("swap", key)
                swap_op_cache[key] = sop
            routed_ops.append(sop)
        elif p0 == -2:
            routed_ops.append(special_ops[ev_idx])
        elif p1 >= 0:
            op = ops[nid]
            routed_ops.append(
                Operation(
                    op.name,
                    (p0, p1),
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    op.blocks,
                )
            )
        elif p0 >= 0:
            op = ops[nid]
            routed_ops.append(
                Operation(
                    op.name,
                    (p0,),
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    op.blocks,
                )
            )
        else:
            routed_ops.append(ops[nid])

    final_layout = {i: l2p[i] for i in range(n_log)}
    routed = Circuit(
        n_phys,
        operations=tuple(routed_ops),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase,
    )
    return routed, initial_layout, final_layout, swap_count


def _lightsabre_route(
    circuit: Circuit,
    target: BackendTarget,
    *,
    lookahead_size: int = 20,
    lookahead_weight: float = 0.5,
    decay_delta: float = 0.001,
    seed: int = 0,
) -> tuple[Circuit, dict[int, int], dict[int, int], int]:
    """LightSABRE-style SWAP router with lookahead, decay, and release-valve deadlock breaker."""
    dag = _build_routing_dag(circuit)
    routed, init_layout, final_layout, swap_count = _lightsabre_route_dag(
        dag,
        circuit,
        target,
        lookahead_size=lookahead_size,
        lookahead_weight=lookahead_weight,
        decay_delta=decay_delta,
        seed=seed,
    )
    assert routed is not None
    return routed, init_layout, final_layout, swap_count


@dataclass(frozen=True)
class TranspileResult:
    """Output of hardware-aware transpilation with layout and routing telemetry."""

    circuit: Circuit
    target: BackendTarget
    final_layout: dict[int, int]
    swaps_inserted: int
    exported: Any = None
    export_format: str | None = None
    initial_layout: dict[int, int] = field(default_factory=dict)


def transpile(
    program: Any,
    target: BackendTarget,
    *,
    optimization_level: Literal[0, 1, 2, 3] = 2,
    routing_trials: int = 4,
    export_format: str | None = None,
    seed: int = 0,
) -> TranspileResult:
    """Transpile a Circuit (or Qiskit/PennyLane/Cirq/OpenQASM3 program) to a hardware BackendTarget.

    Pipeline:
    1. Ingest any supported framework program into OpenQML IR.
    2. Run ZX-calculus / phase-polynomial optimization (for optimization_level >= 1).
    3. Multi-trial LightSABRE SWAP routing onto target.coupling_edges.
    4. Native gate basis lowering (IBM Heron, IonQ Forte, Google Willow).
    5. Optional cross-framework export ('qiskit', 'pennylane', 'cirq', 'openqasm3', 'qir').
    """
    if isinstance(optimization_level, bool) or optimization_level not in (0, 1, 2, 3):
        raise ValidationError(
            f"optimization_level must be one of 0, 1, 2, 3; got {optimization_level!r}."
        )
    if (
        isinstance(routing_trials, bool)
        or not isinstance(routing_trials, int)
        or routing_trials < 1
    ):
        raise ValidationError(f"routing_trials must be an integer >= 1; got {routing_trials!r}.")
    if isinstance(program, Circuit):
        circuit = program
    else:
        from .conversion import convert

        circuit = convert(program, target="ir").value

    circuit = _decompose_multi_qubit(circuit)
    if optimization_level >= 1:
        circuit = optimize_zx(circuit, strategy="full_reduce").circuit

    dag = _build_routing_dag(circuit)
    best_routed = None
    best_initial_layout: dict[int, int] = {}
    best_layout: dict[int, int] = {}
    best_swaps = 10**9
    last_error: ValidationError | None = None
    trials = max(1, int(routing_trials))
    for t in range(trials):
        try:
            routed, init_layout, layout, swaps = _lightsabre_route_dag(
                dag,
                circuit,
                target,
                seed=seed + t,
                max_swaps=best_swaps if best_routed is not None else None,
            )
        except ValidationError as exc:
            last_error = exc
            continue
        if routed is not None and swaps < best_swaps:
            best_swaps = swaps
            best_routed = routed
            best_initial_layout = init_layout
            best_layout = layout
            if swaps == 0:
                break
    if best_routed is None:
        if last_error is not None:
            raise last_error
        raise ValidationError("Routing failed for all trials.")

    fuse_native = optimization_level >= 2 and not best_routed.has_effects
    lowered_ops, phase_delta = _lower_ops_to_basis(best_routed.operations, target, fuse=fuse_native)
    gp = best_routed.global_phase + phase_delta if phase_delta != 0.0 else best_routed.global_phase
    lowered = Circuit(
        target.num_qubits,
        operations=tuple(lowered_ops),
        num_clbits=best_routed.num_clbits,
        global_phase=gp,
    )
    _validate_basis_gates(lowered, target)

    exported = None
    if export_format is not None:
        if export_format == "qir":
            from .qir import _requires_adaptive_profile, export_qir

            qir_profile = "adaptive" if _requires_adaptive_profile(lowered) else "base"
            exported = export_qir(lowered, profile=qir_profile)
        else:
            from .conversion import convert

            export_circuit = lowered
            if (
                export_format == "openqasm2"
                and not best_routed.global_phase.parameters
                and best_routed.global_phase.constant == 0.0
                and (lowered.global_phase.parameters or lowered.global_phase.constant != 0.0)
            ):
                export_circuit = Circuit(
                    lowered.num_qubits,
                    operations=lowered.operations,
                    num_clbits=lowered.num_clbits,
                    global_phase=0.0,
                )
            exported = convert(export_circuit, source="ir", target=export_format).value

    return TranspileResult(
        circuit=lowered,
        target=target,
        final_layout=best_layout,
        swaps_inserted=best_swaps,
        exported=exported,
        export_format=export_format,
        initial_layout=best_initial_layout,
    )


__all__ = [
    "BackendTarget",
    "KAKDecomposition",
    "TranspileResult",
    "kak_decompose",
    "transpile",
]
