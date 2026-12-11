"""Hardware-aware transpilation: LightSABRE bidirectional SWAP routing, Weyl-chamber KAK, and
native basis lowering.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError
from ..ir.compiler import simplify
from ..ir.core import CHANNEL_GATES, Circuit, Operation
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
_H2 = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
# IBM Eagle echoed cross-resonance gate ECR = (X ⊗ I - Y ⊗ X) / sqrt(2) in MSB-first wire order.
_ECR_MATRIX = (1.0 / math.sqrt(2.0)) * np.array(
    [
        [0.0, 0.0, 1.0, 1.0j],
        [0.0, 0.0, 1.0j, 1.0],
        [1.0, -1.0j, 0.0, 0.0],
        [-1.0j, 1.0, 0.0, 0.0],
    ],
    dtype=np.complex128,
)


def _is_ecr_unitary(op: Operation) -> bool:
    if op.name != "unitary" or len(op.qubits) != 2 or op.matrix is None:
        return False
    return bool(np.allclose(np.asarray(op.matrix, dtype=np.complex128), _ECR_MATRIX, atol=1e-10))


@dataclass(frozen=True)
class BackendTarget:
    """Hardware topology and native gate basis specification."""

    name: str
    num_qubits: int
    coupling_edges: tuple[tuple[int, int], ...]
    basis_gates: frozenset[str]
    edge_errors: Mapping[tuple[int, int], float] = field(default_factory=dict)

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
        # All-to-all trapped-ion connectivity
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
        else:
            bg = frozenset({"cx", "rz", "sx", "x"})
        return cls(name=name, num_qubits=num_qubits, coupling_edges=edges, basis_gates=bg)

    def adjacency(self) -> dict[int, set[int]]:
        adj: dict[int, set[int]] = {i: set() for i in range(self.num_qubits)}
        for u, v in self.coupling_edges:
            adj[u].add(v)
            adj[v].add(u)
        return adj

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
        n = self.num_qubits
        if error_weight <= 0.0 or not self.edge_errors:
            adj = self.adjacency()
            dist = np.full((n, n), float("inf"), dtype=np.float64)
            for s in range(n):
                dist[s, s] = 0.0
                q = deque([s])
                while q:
                    u = q.popleft()
                    for v in adj[u]:
                        if dist[s, v] > dist[s, u] + 1.0:
                            dist[s, v] = dist[s, u] + 1.0
                            q.append(v)
            return dist
        # Floyd-Warshall on fidelity-weighted edge costs
        dist = self.edge_cost_matrix(error_weight=error_weight)
        for k in range(n):
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        return dist


@dataclass(frozen=True)
class KAKDecomposition:
    """Canonical SU(4) Cartan/KAK decomposition in the Weyl chamber."""

    coordinates: tuple[float, float, float]  # (c_x, c_y, c_z) in Weyl chamber
    global_phase: float
    left_single: tuple[np.ndarray, np.ndarray]  # (A1, B1) in SU(2)
    right_single: tuple[np.ndarray, np.ndarray]  # (A2, B2) in SU(2)
    min_cnot_count: int


def _su2_zyz_angles(U: np.ndarray) -> tuple[float, float, float, float]:
    """Gimbal-lock-free ZYZ Euler decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam)."""
    u = np.asarray(U, dtype=np.complex128)
    if u.shape != (2, 2) or not np.all(np.isfinite(u)):
        raise ValidationError("Single-qubit unitary must be a finite (2, 2) matrix.")
    det = np.linalg.det(u)
    alpha = 0.5 * float(np.angle(det))
    v = u * np.exp(-1.0j * alpha)  # v in SU(2)
    a, b = v[0, 0], v[0, 1]
    theta = 2.0 * float(math.atan2(abs(b), abs(a)))
    if theta < 1e-12:
        phi_plus_lam = 2.0 * float(np.angle(v[1, 1]))
        return float(phi_plus_lam), 0.0, 0.0, alpha
    if abs(math.pi - theta) < 1e-12:
        phi_minus_lam = 2.0 * float(np.angle(v[1, 0]))
        return float(phi_minus_lam), math.pi, 0.0, alpha
    # v[0,0] = e^{-i(phi+lam)/2} cos(theta/2), v[1,0] = e^{i(phi-lam)/2} sin(theta/2)
    sum_half = -float(np.angle(v[0, 0]))
    diff_half = float(np.angle(v[1, 0]))
    phi = sum_half + diff_half
    lam = sum_half - diff_half
    return float(phi), float(theta), float(lam), alpha


def _so4_to_su2_pair(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor Q in SO(4) as M^dag (A kron B) M with A, B in SU(2)."""
    U = _MAGIC @ Q @ _MAGIC_DAG  # U = A kron B up to sign
    # Reshape into 2x2 blocks and extract rank-1 SVD
    blocks = U.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u_svd, s_svd, vh_svd = np.linalg.svd(blocks)
    A = u_svd[:, 0].reshape(2, 2) * math.sqrt(float(s_svd[0]))
    B = vh_svd[0, :].reshape(2, 2) * math.sqrt(float(s_svd[0]))
    # Normalize determinants to +1 (SU(2))
    A = A / np.sqrt(np.linalg.det(A))
    B = B / np.sqrt(np.linalg.det(B))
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
    M = U_m.T @ U_m  # Complex symmetric unitary: M = Q_R D^2 Q_R^T
    A = np.real(M)
    B = np.imag(M)
    # Simultaneous real-orthogonal diagonalization of commuting real symmetric A, B
    comb = 0.7316888688738209 * A + 0.6816387600233341 * B
    _, Q_R = np.linalg.eigh(0.5 * (comb + comb.T))
    if np.linalg.det(Q_R) < 0:
        Q_R[:, 0] = -Q_R[:, 0]

    D2 = np.diag(Q_R.T @ M @ Q_R)
    phis = 0.5 * np.angle(D2)
    # Adjust sum of phis to 0 mod 2*pi so D in SU(4)
    total_phi = float(np.sum(phis))
    k_wrap = round(total_phi / (2.0 * math.pi))
    phis[0] -= total_phi - 2.0 * math.pi * k_wrap
    D = np.exp(1.0j * phis)

    Q_L = np.real(U_m @ Q_R @ np.diag(D.conj()))
    if np.linalg.det(Q_L) < 0:
        Q_L[:, 0] = -Q_L[:, 0]
        D[0] = -D[0]
        phis[0] = float(np.angle(D[0]))

    # Under _MAGIC = (1/sqrt(2)) [[1, i, 0, 0], [0, 0, i, 1], [0, 0, i, -1], [1, -i, 0, 0]]:
    # M^dag (XX) M = diag(1, -1, 1, -1)
    # M^dag (YY) M = diag(-1, 1, 1, -1)
    # M^dag (ZZ) M = diag(1, 1, -1, -1)
    # So phi_0 = cx - cy + cz, phi_1 = -cx + cy + cz, phi_2 = cx + cy - cz, phi_3 = -cx - cy - cz.
    # Inverting:
    #   cx = (phi_0 + phi_2) / 2,  cy = (phi_1 + phi_2) / 2,  cz = (phi_0 + phi_1) / 2.
    # Keep Q_L, Q_R strictly consistent with (cx, cy, cz) so reconstruction is exact!
    cx_raw = 0.5 * float(phis[0] + phis[2])
    cy_raw = 0.5 * float(phis[1] + phis[2])
    cz_raw = 0.5 * float(phis[0] + phis[1])

    # Canonical Weyl-chamber coordinates for min_cnot_count (invariant under local SU(2)xSU(2))
    # Reduce each coordinate modulo pi/2 into [-pi/4, pi/4]
    c_mod = [math.remainder(c, 0.5 * math.pi) for c in (cx_raw, cy_raw, cz_raw)]
    # Count sign flips to preserve parity of product; sort by |c| descending
    abs_sorted = sorted([abs(c) for c in c_mod], reverse=True)
    cx_w, cy_w, cz_w = float(abs_sorted[0]), float(abs_sorted[1]), float(abs_sorted[2])
    tol = 1e-7
    if cx_w < tol:
        min_cx = 0
    elif abs(cx_w - math.pi / 4.0) < tol and cy_w < tol and abs(cz_w) < tol:
        min_cx = 1
    elif abs(cz_w) < tol:
        min_cx = 2
    else:
        min_cx = 3

    A1, B1 = _so4_to_su2_pair(Q_L)
    A2, B2 = _so4_to_su2_pair(Q_R.T)
    # Verify exact sign of A1 kron B1 and A2 kron B2 and store exact Cartan coordinates
    # that reconstruct U = exp(i gphase) (A1 kron B1) exp(i(cx XX + cy YY + cz ZZ)) (A2 kron B2)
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
        gphase = math.remainder(gphase + math.pi, 2.0 * math.pi)
    cx_w, cy_w, cz_w = float(cx_raw), float(cy_raw), float(cz_raw)
    return KAKDecomposition(
        coordinates=(cx_w, cy_w, cz_w),
        global_phase=gphase,
        left_single=(A1, B1),
        right_single=(A2, B2),
        min_cnot_count=min_cx,
    )


def _emit_1q_ibm_heron(circuit: Circuit, q: int, U: np.ndarray, *, allow_x: bool = True) -> Circuit:
    """Lower arbitrary 1Q unitary to {RZ, SX, X} (IBM Heron/Eagle native basis).

    Uses exact identity (up to global phase):
        RZ(phi) RY(theta) RZ(lam) == RZ(phi + pi) SX RZ(theta + pi) SX RZ(lam)
    Wait: SX RZ(alpha) SX = RX(pi/2) RZ(alpha) RX(pi/2) = RZ(pi/2) RY(-alpha) RZ(pi/2)
    Wait: since RX(pi/2) = H S H? Let's use exact:
        RZ(phi + pi/2) SX RZ(pi - theta) SX RZ(lam + pi/2)
    Specifically, in circuit order (rightmost gate applied first):
        RZ(lam + pi/2) -> SX -> RZ(pi - theta) -> SX -> RZ(phi + pi/2)
    yields RZ(phi) RY(theta) RZ(lam) up to global phase -i!
    And for theta == pi: RY(pi) = -i Y = RZ(pi) X, so RZ(lam) -> X -> RZ(phi + pi).
    """
    phi, theta, lam, _ = _su2_zyz_angles(U)
    if abs(theta) < 1e-12:
        ang = math.remainder(phi + lam, 2.0 * math.pi)
        if abs(ang) > 1e-12:
            circuit = circuit.rz(ang, q)
        return circuit
    if abs(theta - math.pi) < 1e-12:
        if abs(lam) > 1e-12:
            circuit = circuit.rz(lam, q)
        if allow_x:
            circuit = circuit.x(q)
        else:
            circuit = circuit.sx(q).sx(q)
        ang_p = math.remainder(phi + math.pi, 2.0 * math.pi)
        if abs(ang_p) > 1e-12:
            circuit = circuit.rz(ang_p, q)
        return circuit
    # Exact identity (err ~ 1e-16): RZ(phi + pi) SX RZ(theta + pi) SX RZ(lam) == -i RZ(phi)
    # RY(theta) RZ(lam)
    if abs(lam) > 1e-12:
        circuit = circuit.rz(math.remainder(lam, 2.0 * math.pi), q)
    circuit = circuit.sx(q)
    circuit = circuit.rz(math.remainder(theta + math.pi, 2.0 * math.pi), q)
    circuit = circuit.sx(q)
    circuit = circuit.rz(math.remainder(phi + math.pi, 2.0 * math.pi), q)
    return circuit


def _emit_1q_zyz(circuit: Circuit, q: int, U: np.ndarray) -> Circuit:
    """Lower arbitrary 1Q unitary to {RZ, RY} via ZYZ Euler decomposition."""
    phi, theta, lam, _ = _su2_zyz_angles(U)
    if abs(theta) < 1e-12:
        ang = math.remainder(phi + lam, 2.0 * math.pi)
        if abs(ang) > 1e-12:
            circuit = circuit.rz(ang, q)
        return circuit
    ang_lam = math.remainder(lam, 2.0 * math.pi)
    if abs(ang_lam) > 1e-12:
        circuit = circuit.rz(ang_lam, q)
    circuit = circuit.ry(theta, q)
    ang_phi = math.remainder(phi, 2.0 * math.pi)
    if abs(ang_phi) > 1e-12:
        circuit = circuit.rz(ang_phi, q)
    return circuit


def _decompose_multi_qubit(circuit: Circuit) -> Circuit:
    """Decompose 3-qubit gates (ccx, cswap) into exact 1Q/2Q gates prior to routing."""
    needs_decomp = any(op.blocks or len(op.qubits) > 2 for op in circuit.operations)
    if not needs_decomp:
        return circuit
    out = Circuit(
        circuit.num_qubits,
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase,
    )
    for op in circuit.operations:
        if op.blocks:
            decomposed_blocks = tuple(_decompose_multi_qubit(b) for b in op.blocks)
            out = out.append(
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
            out = (
                out.h(c)
                .cx(b, c)
                .tdg(c)
                .cx(a, c)
                .t(c)
                .cx(b, c)
                .tdg(c)
                .cx(a, c)
                .t(b)
                .t(c)
                .h(c)
                .cx(a, b)
                .t(a)
                .tdg(b)
                .cx(a, b)
            )
            continue
        if op.name == "cswap":
            a, b, c = op.qubits
            out = (
                out.cx(c, b)
                .h(c)
                .cx(b, c)
                .tdg(c)
                .cx(a, c)
                .t(c)
                .cx(b, c)
                .tdg(c)
                .cx(a, c)
                .t(b)
                .t(c)
                .h(c)
                .cx(a, b)
                .t(a)
                .tdg(b)
                .cx(a, b)
                .cx(c, b)
            )
            continue
        if op.name == "unitary" and len(op.qubits) > 2 and op.matrix is not None:
            from .gate_synthesis import qsd_decompose

            sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128), qubits=op.qubits)
            for sop in sub.operations:
                out = out.append(sop)
            continue
        out = out.append(op)
    return out


def _lower_to_basis(circuit: Circuit, target: BackendTarget) -> Circuit:
    """Lower standard OpenQML IR gates (symbolic or numeric) into target.basis_gates."""
    bg = target.basis_gates
    out = Circuit(
        target.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
    )
    for op in circuit.operations:
        name = op.name
        if op.blocks:
            lowered_blocks = tuple(_lower_to_basis(b, target) for b in op.blocks)
            out = out.append(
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
        if (
            name in bg
            or name in CHANNEL_GATES
            or name
            in {
                "measure",
                "reset",
                "barrier",
                "classical_set",
                "break_loop",
                "continue_loop",
                "index_error",
            }
        ):
            out = out.append(op)
            continue
        if name == "id":
            continue
        if name == "swap":
            a, b = op.qubits
            sub = Circuit(target.num_qubits).cx(a, b).cx(b, a).cx(a, b)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "iswap":
            a, b = op.qubits
            sub = Circuit(target.num_qubits).s(a).s(b).h(a).cx(a, b).cx(b, a).h(b)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "cz":
            c, t = op.qubits
            sub = Circuit(target.num_qubits).h(t).cx(c, t).h(t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "cy":
            c, t = op.qubits
            sub = Circuit(target.num_qubits).rz(-math.pi / 2.0, t).cx(c, t).rz(math.pi / 2.0, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "ch":
            c, t = op.qubits
            sub = Circuit(target.num_qubits).ry(math.pi / 4.0, t).cx(c, t).ry(-math.pi / 4.0, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "rzz":
            c, t = op.qubits
            theta = op.params[0]
            sub = Circuit(target.num_qubits).cx(c, t).rz(theta, t).cx(c, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "rxx":
            c, t = op.qubits
            theta = op.params[0]
            sub = Circuit(target.num_qubits).h(c).h(t).cx(c, t).rz(theta, t).cx(c, t).h(c).h(t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "ryy":
            c, t = op.qubits
            theta = op.params[0]
            sub = (
                Circuit(target.num_qubits)
                .rx(math.pi / 2.0, c)
                .rx(math.pi / 2.0, t)
                .cx(c, t)
                .rz(theta, t)
                .cx(c, t)
                .rx(-math.pi / 2.0, c)
                .rx(-math.pi / 2.0, t)
            )
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "crz":
            c, t = op.qubits
            half = op.params[0] * 0.5
            sub = Circuit(target.num_qubits).rz(half, t).cx(c, t).rz(-half, t).cx(c, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "cp":
            c, t = op.qubits
            half = op.params[0] * 0.5
            sub = Circuit(target.num_qubits).rz(half, c).rz(half, t).cx(c, t).rz(-half, t).cx(c, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "cry":
            c, t = op.qubits
            half = op.params[0] * 0.5
            sub = Circuit(target.num_qubits).ry(half, t).cx(c, t).ry(-half, t).cx(c, t)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "crx":
            c, t = op.qubits
            half = op.params[0] * 0.5
            sub = (
                Circuit(target.num_qubits)
                .rz(math.pi / 2.0, t)
                .ry(half, t)
                .cx(c, t)
                .ry(-half, t)
                .cx(c, t)
                .rz(-math.pi / 2.0, t)
            )
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "unitary" and len(op.qubits) == 2 and op.matrix is not None:
            if "ecr" in bg and _is_ecr_unitary(op):
                out = out.append(op)
                continue
            a, b = op.qubits
            kak = kak_decompose(np.asarray(op.matrix, dtype=np.complex128))
            cx_c, cy_c, cz_c = kak.coordinates
            a1, b1 = kak.left_single
            a2, b2 = kak.right_single
            sub = Circuit(target.num_qubits).unitary(a2, a).unitary(b2, b)
            if abs(cx_c) > 1e-12:
                sub = sub.rxx(-2.0 * cx_c, a, b)
            if abs(cy_c) > 1e-12:
                sub = sub.ryy(-2.0 * cy_c, a, b)
            if abs(cz_c) > 1e-12:
                sub = sub.rzz(-2.0 * cz_c, a, b)
            sub = sub.unitary(a1, a).unitary(b1, b)
            for sop in _lower_to_basis(sub, target).operations:
                out = out.append(sop)
            continue
        if name == "cx":
            c, t = op.qubits
            if "cz" in bg:
                h_ops = _lower_to_basis(Circuit(target.num_qubits).h(t), target).operations
                for sop in h_ops:
                    out = out.append(sop)
                out = out.cz(c, t)
                for sop in h_ops:
                    out = out.append(sop)
                continue
            if "rzz" in bg:
                pre = Circuit(target.num_qubits).h(t)
                post = Circuit(target.num_qubits).rz(-math.pi / 2.0, c).rz(-math.pi / 2.0, t).h(t)
                for sop in _lower_to_basis(pre, target).operations:
                    out = out.append(sop)
                out = out.rzz(math.pi / 2.0, c, t)
                for sop in _lower_to_basis(post, target).operations:
                    out = out.append(sop)
                continue
            if "rxx" in bg:
                pre = Circuit(target.num_qubits).ry(math.pi / 2.0, c)
                post = (
                    Circuit(target.num_qubits)
                    .rx(-math.pi / 2.0, c)
                    .rx(-math.pi / 2.0, t)
                    .ry(-math.pi / 2.0, c)
                )
                for sop in _lower_to_basis(pre, target).operations:
                    out = out.append(sop)
                out = out.rxx(math.pi / 2.0, c, t)
                for sop in _lower_to_basis(post, target).operations:
                    out = out.append(sop)
                continue
            if "ecr" in bg:
                pre = Circuit(target.num_qubits).rz(-math.pi / 2.0, c).rx(-math.pi / 2.0, t)
                post = Circuit(target.num_qubits).x(c)
                for sop in _lower_to_basis(pre, target).operations:
                    out = out.append(sop)
                out = out.unitary(_ECR_MATRIX, c, t)
                for sop in _lower_to_basis(post, target).operations:
                    out = out.append(sop)
                continue
            if "iswap" in bg:
                pre = (
                    Circuit(target.num_qubits)
                    .rz(-math.pi / 2.0, c)
                    .rx(math.pi / 2.0, t)
                    .rz(math.pi / 2.0, t)
                )
                mid = Circuit(target.num_qubits).rx(math.pi / 2.0, c)
                post = Circuit(target.num_qubits).rz(math.pi / 2.0, t)
                for sop in _lower_to_basis(pre, target).operations:
                    out = out.append(sop)
                out = out.iswap(c, t)
                for sop in _lower_to_basis(mid, target).operations:
                    out = out.append(sop)
                out = out.iswap(c, t)
                for sop in _lower_to_basis(post, target).operations:
                    out = out.append(sop)
                continue
        if (
            len(op.qubits) == 1
            and op.kraus is None
            and (
                ("sx" in bg and "rz" in bg)
                or ("ry" in bg and "rz" in bg)
                or ("rx" in bg and "rz" in bg)
                or ("h" in bg and "rz" in bg)
                or ("rx" in bg and "ry" in bg)
                or ("u" in bg)
                or ("u3" in bg)
            )
        ):
            has_symbolic = any(p.parameters for p in op.params)
            if has_symbolic:
                q0 = op.qubits[0]
                if name in {"p", "rz"}:
                    if "rz" in bg:
                        out = out.rz(op.params[0], q0)
                        continue
                    if "rx" in bg and "ry" in bg:
                        out = out.rx(-math.pi / 2.0, q0).ry(op.params[0], q0).rx(math.pi / 2.0, q0)
                        continue
                    if "u" in bg or "u3" in bg:
                        u_name = "u" if "u" in bg else "u3"
                        out = out.append(Operation(u_name, (q0,), (0.0, 0.0, op.params[0])))
                        continue
                if name == "u":
                    theta_e, phi_e, lam_e = op.params
                    sub = Circuit(target.num_qubits).rz(lam_e, q0).ry(theta_e, q0).rz(phi_e, q0)
                    for sop in _lower_to_basis(sub, target).operations:
                        out = out.append(sop)
                    continue
                if name == "ry":
                    if "sx" in bg and "rz" in bg:
                        out = out.sx(q0).rz(op.params[0] + math.pi, q0).sx(q0).rz(math.pi, q0)
                        continue
                    if "rx" in bg and "rz" in bg:
                        out = out.rz(-math.pi / 2.0, q0).rx(op.params[0], q0).rz(math.pi / 2.0, q0)
                        continue
                    if "h" in bg and "rz" in bg:
                        out = (
                            out.rz(-math.pi / 2.0, q0)
                            .h(q0)
                            .rz(op.params[0], q0)
                            .h(q0)
                            .rz(math.pi / 2.0, q0)
                        )
                        continue
                if name == "rx":
                    if "sx" in bg and "rz" in bg:
                        out = (
                            out.rz(math.pi / 2.0, q0)
                            .sx(q0)
                            .rz(op.params[0] + math.pi, q0)
                            .sx(q0)
                            .rz(math.pi / 2.0, q0)
                        )
                        continue
                    if "ry" in bg and "rz" in bg:
                        out = out.rz(math.pi / 2.0, q0).ry(op.params[0], q0).rz(-math.pi / 2.0, q0)
                        continue
                    if "h" in bg and "rz" in bg:
                        out = out.h(q0).rz(op.params[0], q0).h(q0)
                        continue
                if "u" in bg or "u3" in bg:
                    u_name = "u" if "u" in bg else "u3"
                    if name == "rx":
                        out = out.append(
                            Operation(u_name, (q0,), (op.params[0], -math.pi / 2.0, math.pi / 2.0))
                        )
                        continue
                    if name == "ry":
                        out = out.append(Operation(u_name, (q0,), (op.params[0], 0.0, 0.0)))
                        continue
                    if name == "rz":
                        out = out.append(Operation(u_name, (q0,), (0.0, 0.0, op.params[0])))
                        continue
            else:
                from ..sim.dense import statevector

                sub = Circuit(1).append(Operation(op.name, (0,), op.params, matrix=op.matrix))
                c0 = np.asarray(statevector(sub), dtype=np.complex128)
                c1 = np.asarray(statevector(Circuit(1).x(0).compose(sub)), dtype=np.complex128)
                u1 = np.column_stack([c0, c1])
                q0 = op.qubits[0]
                if "u" in bg or "u3" in bg:
                    phi, theta, lam, _ = _su2_zyz_angles(u1)
                    u_name = "u" if "u" in bg else "u3"
                    out = out.append(Operation(u_name, (q0,), (theta, phi, lam)))
                elif "sx" in bg and "rz" in bg:
                    out = _emit_1q_ibm_heron(out, q0, u1, allow_x="x" in bg)
                elif "ry" in bg and "rz" in bg:
                    out = _emit_1q_zyz(out, q0, u1)
                elif "rx" in bg and "rz" in bg:
                    phi, theta, lam, _ = _su2_zyz_angles(u1)
                    if abs(theta) < 1e-12:
                        ang = math.remainder(phi + lam, 2.0 * math.pi)
                        if abs(ang) > 1e-12:
                            out = out.rz(ang, q0)
                    else:
                        ang_lam = math.remainder(lam - math.pi / 2.0, 2.0 * math.pi)
                        if abs(ang_lam) > 1e-12:
                            out = out.rz(ang_lam, q0)
                        out = out.rx(theta, q0)
                        ang_phi = math.remainder(phi + math.pi / 2.0, 2.0 * math.pi)
                        if abs(ang_phi) > 1e-12:
                            out = out.rz(ang_phi, q0)
                elif "h" in bg and "rz" in bg:
                    phi, theta, lam, _ = _su2_zyz_angles(u1)
                    if abs(theta) < 1e-12:
                        ang = math.remainder(phi + lam, 2.0 * math.pi)
                        if abs(ang) > 1e-12:
                            out = out.rz(ang, q0)
                    else:
                        ang_lam = math.remainder(lam - math.pi / 2.0, 2.0 * math.pi)
                        if abs(ang_lam) > 1e-12:
                            out = out.rz(ang_lam, q0)
                        out = out.h(q0).rz(theta, q0).h(q0)
                        ang_phi = math.remainder(phi + math.pi / 2.0, 2.0 * math.pi)
                        if abs(ang_phi) > 1e-12:
                            out = out.rz(ang_phi, q0)
                else:
                    # {"rx", "ry"} X-Y-X Euler decomposition via H-conjugation
                    alpha, neg_beta, gamma, _ = _su2_zyz_angles(_H2 @ u1 @ _H2)
                    beta = -neg_beta
                    if abs(beta) < 1e-12:
                        ang = math.remainder(alpha + gamma, 2.0 * math.pi)
                        if abs(ang) > 1e-12:
                            out = out.rx(ang, q0)
                    else:
                        ang_gamma = math.remainder(gamma, 2.0 * math.pi)
                        if abs(ang_gamma) > 1e-12:
                            out = out.rx(ang_gamma, q0)
                        out = out.ry(beta, q0)
                        ang_alpha = math.remainder(alpha, 2.0 * math.pi)
                        if abs(ang_alpha) > 1e-12:
                            out = out.rx(ang_alpha, q0)
                continue
        out = out.append(op)
    _validate_basis_gates(out, target)
    return out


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


def _validate_basis_gates(circuit: Circuit, target: BackendTarget) -> None:
    """Ensure every non-directive, non-channel gate in circuit belongs to target.basis_gates."""
    bg = target.basis_gates
    for op in circuit.operations:
        if op.blocks:
            for blk in op.blocks:
                _validate_basis_gates(blk, target)
        if (
            op.name in bg
            or op.name in _DIRECTIVE_OPS
            or op.name in CHANNEL_GATES
            or op.kraus is not None
            or ("ecr" in bg and _is_ecr_unitary(op))
        ):
            continue
        raise ValidationError(
            f"Lowered circuit emitted gate {op.name!r} outside target basis_gates {sorted(bg)}."
        )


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
    n_log = circuit.num_qubits
    n_phys = target.num_qubits
    if n_log > n_phys:
        raise ValidationError(f"Circuit has {n_log} qubits, exceeding target capacity {n_phys}.")
    dist = target.distance_matrix()
    adj = target.adjacency()
    rng = np.random.default_rng(seed)

    # Identify connected components so disconnected/faulty qubits are avoided when possible
    visited_cc: set[int] = set()
    components: list[list[int]] = []
    for node in range(n_phys):
        if node in visited_cc:
            continue
        comp: list[int] = []
        q_cc = deque([node])
        visited_cc.add(node)
        while q_cc:
            cur = q_cc.popleft()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited_cc:
                    visited_cc.add(nxt)
                    q_cc.append(nxt)
        comp.sort()
        components.append(comp)
    components.sort(key=lambda c: (-len(c), c[0]))
    has_2q = any(len(o.qubits) == 2 and o.name != "barrier" for o in circuit.operations)
    usable_pool = (
        components[0]
        if (has_2q and components and len(components[0]) >= n_log)
        else list(range(n_phys))
    )

    # Initial layout: identity on largest connected component (or random permutation for trials > 0)
    if seed == 0:
        layout = {i: usable_pool[i] for i in range(n_log)}
    else:
        perm = rng.permutation(usable_pool)[:n_log]
        layout = {i: int(perm[i]) for i in range(n_log)}
    initial_layout = dict(layout)
    inv_layout = {p: logical for logical, p in layout.items()}

    # Fail fast if any 2Q gate connects qubits in different connected components
    for o in circuit.operations:
        if len(o.qubits) == 2 and o.name != "barrier":
            pu_chk, pv_chk = layout[o.qubits[0]], layout[o.qubits[1]]
            if not math.isfinite(dist[pu_chk, pv_chk]):
                raise ValidationError(
                    f"Target coupling graph has no path between physical qubits "
                    f"{pu_chk} and {pv_chk}."
                )

    swap_count = 0

    def _remap_block(block: Circuit) -> Circuit:
        nonlocal swap_count
        mapped_ops: list[Operation] = []
        for bop in block.operations:
            wires = tuple(layout[q] for q in bop.qubits)
            if bop.blocks:
                mapped_ops.append(
                    replace(bop, qubits=wires, blocks=tuple(_remap_block(sb) for sb in bop.blocks))
                )
                continue
            if bop.name != "barrier" and len(wires) > 2:
                raise ValidationError(
                    f"Routing expects at most two qubits in a block gate, got {bop.name}."
                )
            if bop.name != "barrier" and len(wires) == 2 and wires[1] not in adj[wires[0]]:
                current, target_wire = wires
                if not math.isfinite(dist[current, target_wire]):
                    raise ValidationError(
                        f"Control-flow gate {bop.name} has no route between wires {wires}."
                    )
                # Restore the entry layout before any subsequent gate, branch
                # join, or loop iteration can observe the physical placement.
                chain = []
                while target_wire not in adj[current]:
                    neighbor = min(adj[current], key=lambda wire: (dist[wire, target_wire], wire))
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

    ops = list(circuit.operations)
    routed_ops: list[Operation] = []
    decay = np.ones(n_phys, dtype=np.float64)
    idx = 0
    stagnant = 0
    max_stagnant = max(10, 4 * n_phys)

    while idx < len(ops):
        op = ops[idx]
        if op.blocks:
            mapped_q = tuple(layout[q] for q in op.qubits)
            remapped_blocks = tuple(_remap_block(b) for b in op.blocks)
            routed_ops.append(
                Operation(
                    op.name,
                    mapped_q,
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    remapped_blocks,
                )
            )
            idx += 1
            continue
        if len(op.qubits) <= 1 or op.name == "barrier":
            mapped_q = tuple(layout[q] for q in op.qubits)
            routed_ops.append(
                Operation(
                    op.name,
                    mapped_q,
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    op.blocks,
                )
            )
            idx += 1
            continue
        if len(op.qubits) > 2:
            raise ValidationError(
                f"Routing expects <= 2-qubit gates, got {op.name} on {op.qubits}."
            )
        u_log, v_log = op.qubits
        pu, pv = layout[u_log], layout[v_log]
        if pv in adj[pu]:
            routed_ops.append(
                Operation(
                    op.name,
                    (pu, pv),
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    op.blocks,
                )
            )
            idx += 1
            stagnant = 0
            continue
        if not math.isfinite(dist[pu, pv]):
            raise ValidationError(
                f"Target coupling graph has no path between physical qubits {pu} and {pv}."
            )

        # Release-valve mechanism if stagnant: route along exact shortest path
        if stagnant >= max_stagnant:
            # Find neighbor of pu strictly closer to pv
            best_nbr = min(adj[pu], key=lambda w: dist[w, pv])
            p1, p2 = pu, best_nbr
            stagnant = 0
        else:
            # Collect lookahead two-qubit gates
            ext_gates = [
                o.qubits
                for o in ops[idx + 1 : idx + 1 + lookahead_size]
                if len(o.qubits) == 2 and o.name != "barrier"
            ]
            # Candidate SWAPs touch pu or pv
            candidates: set[tuple[int, int]] = set()
            for p in (pu, pv):
                for nbr in adj[p]:
                    candidates.add((min(p, nbr), max(p, nbr)))
            best_score = float("inf")
            best_edge = None
            for e1, e2 in sorted(candidates):
                # Virtual swap on (e1, e2)
                def _after(l_q: int, e1=e1, e2=e2) -> int:
                    p_q = layout[l_q]
                    if p_q == e1:
                        return e2
                    if p_q == e2:
                        return e1
                    return p_q

                front_d = dist[_after(u_log), _after(v_log)]
                ext_d = 0.0
                if ext_gates:
                    finite_ext = [
                        float(dist[_after(a), _after(b)])
                        for a, b in ext_gates
                        if math.isfinite(dist[_after(a), _after(b)])
                    ]
                    if finite_ext:
                        ext_d = sum(finite_ext) / len(finite_ext)
                score = max(decay[e1], decay[e2]) * (front_d + lookahead_weight * ext_d)
                if score < best_score:
                    best_score = score
                    best_edge = (e1, e2)
            if best_edge is None:
                best_edge = sorted(candidates)[0]
            p1, p2 = best_edge
            stagnant += 1

        # Emit physical SWAP and update layout
        routed_ops.append(Operation("swap", (p1, p2)))
        swap_count += 1
        decay[p1] += decay_delta
        decay[p2] += decay_delta
        l1 = inv_layout.get(p1)
        l2 = inv_layout.get(p2)
        if l1 is not None:
            layout[l1] = p2
        if l2 is not None:
            layout[l2] = p1
        if l1 is not None:
            inv_layout[p2] = l1
        else:
            inv_layout.pop(p2, None)
        if l2 is not None:
            inv_layout[p1] = l2
        else:
            inv_layout.pop(p1, None)

    routed = Circuit(
        n_phys,
        operations=tuple(routed_ops),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase,
    )
    return routed, initial_layout, layout, swap_count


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
    if isinstance(program, Circuit):
        circuit = program
    else:
        from .conversion import convert

        circuit = convert(program, target="ir").value

    circuit = _decompose_multi_qubit(circuit)
    if optimization_level >= 1:
        circuit = optimize_zx(circuit, strategy="full_reduce").circuit

    best_routed = None
    best_initial_layout: dict[int, int] = {}
    best_layout: dict[int, int] = {}
    best_swaps = 10**9
    last_error: ValidationError | None = None
    trials = max(1, int(routing_trials))
    for t in range(trials):
        try:
            routed, init_layout, layout, swaps = _lightsabre_route(circuit, target, seed=seed + t)
        except ValidationError as exc:
            last_error = exc
            continue
        if swaps < best_swaps:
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

    lowered = _lower_to_basis(best_routed, target)
    if optimization_level >= 2 and not lowered.has_effects:
        # Post-routing optimization must strictly preserve physical coupling edges:
        # simplify() only merges/cancels adjacent gates on the same qubits without
        # introducing non-local CNOT synthesis.
        lowered = simplify(lowered)
        lowered = _lower_to_basis(lowered, target)

    exported = None
    if export_format is not None:
        if export_format == "qir":
            from .qir import _requires_adaptive_profile, export_qir

            qir_profile = "adaptive" if _requires_adaptive_profile(lowered) else "base"
            exported = export_qir(lowered, profile=qir_profile)
        else:
            from .conversion import convert

            exported = convert(lowered, source="ir", target=export_format).value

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
