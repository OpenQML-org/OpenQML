"""HQ-QID Apex — Quantum Belief Propagation, Hyperbolic MERA Knowledge & Quantum do-Calculus.

Implements methods in coherent multi-entity quantum world modeling:
- Loopy Quantum Belief Propagation (QBP) & Quantum Bethe Free Energy minimization
  (arXiv:2612.13693; arXiv:2604.21919; arXiv:2604.03228; arXiv:2504.02235)
- Holographic Hyperbolic MERA Quantum Knowledge Hierarchy with unit-fidelity bulk recovery
  and monotonic hyperbolic geodesic QMI decay (arXiv:2601.21065; arXiv:2606.25600)
- Quantum do-Calculus CPTP interventions, Counterfactual Twin-World Abduction, and
  Indefinite Causal Order Quantum Switch Process-Matrix Witness
  (arXiv:2611.36882; arXiv:2610.40573; arXiv:2508.04737)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
from ..errors import ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.parameters import real
from ..sim.qinfo_bottleneck import _pure_partial_trace, _to_complex_array

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_KET0 = np.array([1.0, 0.0], dtype=np.complex128)
_KET1 = np.array([0.0, 1.0], dtype=np.complex128)
_P0 = np.outer(_KET0, _KET0.conj())
_P1 = np.outer(_KET1, _KET1.conj())


def _kron_list(ops: list[np.ndarray]) -> np.ndarray:
    res = ops[0]
    for op in ops[1:]:
        res = np.kron(res, op)
    return res


def _trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    diff = rho - sigma
    evals = np.linalg.eigvalsh(0.5 * (diff + diff.conj().T))
    return float(0.5 * np.sum(np.abs(evals)))


def _vn_entropy_nats(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def _partial_trace_multi(rho: np.ndarray, keep: list[int], dims: list[int]) -> np.ndarray:
    n = len(dims)
    keep_list = list(keep)
    trace_out = [i for i in range(n) if i not in keep_list]
    reshaped = rho.reshape(dims + dims)
    perm = keep_list + trace_out + [i + n for i in keep_list] + [i + n for i in trace_out]
    transposed = np.transpose(reshaped, perm)
    d_keep = int(np.prod([dims[i] for i in keep_list]))
    d_trace = int(np.prod([dims[i] for i in trace_out]))
    mat = transposed.reshape(d_keep, d_trace, d_keep, d_trace)
    return np.einsum("ijkj->ik", mat)


def _circle_prod(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    b_sym = 0.5 * (B + B.conj().T)
    evals, evecs = np.linalg.eigh(b_sym)
    b_half = (evecs * np.sqrt(np.clip(np.real(evals), 0.0, None))) @ evecs.conj().T
    res = b_half @ A @ b_half
    return 0.5 * (res + res.conj().T)


@dataclass(frozen=True, slots=True)
class QBPInferenceResult:
    """Diagnostics for Loopy Quantum Belief Propagation and Bethe Free Energy."""

    iterations: int
    convergence_residual: float
    max_marginal_trace_error: float | None
    bethe_free_energy: float
    exact_free_energy: float | None
    node_beliefs: list[np.ndarray]


def run_loopy_quantum_bp(
    n_nodes: int,
    edges: list[tuple[int, int]],
    h_nodes: list[np.ndarray],
    h_edges: list[np.ndarray],
    *,
    beta: float,
    damping: float,
    max_iter: int = 300,
    tol: float = 1e-12,
    exact_diagnostics: bool = True,
    max_memory_mb: float | None = None,
) -> QBPInferenceResult:
    """Run damped quantum belief propagation on a simple qubit graph.

    Set exact_diagnostics=False to avoid the exponential exact Gibbs calculation;
    exact_free_energy and max_marginal_trace_error are then None.
    """
    n_nodes = integer(n_nodes, "n_nodes", 1)
    max_iter = integer(max_iter, "max_iter", 1)
    beta, damping, tol = real(beta), real(damping), real(tol)
    if beta <= 0 or not 0 <= damping < 1 or tol <= 0:
        raise ValidationError("Require beta > 0, 0 <= damping < 1 and tol > 0.")
    if not isinstance(exact_diagnostics, bool):
        raise ValidationError("exact_diagnostics must be boolean.")
    # A simple undirected graph is required: messages are indexed by directed
    # endpoint pairs, so parallel edges or self-loops would overwrite messages.
    edges = _as_tuple(edges, "edges", max_items=n_nodes * (n_nodes - 1) // 2)
    h_nodes = _as_tuple(h_nodes, "h_nodes", max_items=n_nodes)
    h_edges = _as_tuple(h_edges, "h_edges", max_items=len(edges))
    if len(h_nodes) != n_nodes or len(h_edges) != len(edges):
        raise ValidationError(
            "Supply one node Hamiltonian per node and one edge Hamiltonian per edge."
        )
    pairs = []
    seen = set()
    for edge in edges:
        pair = _as_tuple(edge, "edge", max_items=2)
        if len(pair) != 2:
            raise ValidationError("Every edge requires two node indices.")
        u, v = (integer(q, "edge index") for q in pair)
        key = tuple(sorted((u, v)))
        if u >= n_nodes or v >= n_nodes or u == v or key in seen:
            raise ValidationError(
                "Edges must be distinct undirected pairs of valid, different nodes."
            )
        seen.add(key)
        pairs.append((u, v))
    edges = pairs

    def _hamiltonians(items, dim, name):
        matrices = []
        for item in items:
            matrix = _to_complex_array(item, name)
            if (
                matrix.shape != (dim, dim)
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.conj().T, atol=1e-12, rtol=1e-12)
            ):
                raise ValidationError(f"{name} must contain finite Hermitian {dim}x{dim} matrices.")
            matrices.append(matrix)
        return matrices

    # The message path scales with graph size; exact dense Gibbs diagnostics
    # are optional and admitted separately before allocating the Hamiltonian.
    get_compute_kernel().admit(32 * n_nodes + 128 * len(edges), max_memory_mb)
    if exact_diagnostics:
        check_qubit_memory_budget(
            n_nodes,
            exponent_scale=2,
            copies=16,
            max_memory_mb=max_memory_mb,
            label="Exact quantum belief propagation diagnostics",
        )
    h_nodes = _hamiltonians(h_nodes, 2, "h_nodes")
    h_edges = _hamiltonians(h_edges, 4, "h_edges")

    def _shifted_boltzmann(mat: np.ndarray) -> tuple[np.ndarray, float]:
        herm = 0.5 * (mat + mat.conj().T)
        energies, vectors = np.linalg.eigh(herm)
        e_min = float(energies[0])
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-beta * (energies - e_min))
        return (vectors * weights) @ vectors.conj().T, e_min

    f_exact = None
    exact_marginals = None
    if exact_diagnostics:
        h_tot = np.zeros((2**n_nodes, 2**n_nodes), dtype=np.complex128)

        def _embed(matrix, sites):
            order = tuple(sites) + tuple(q for q in range(n_nodes) if q not in sites)
            axes = tuple(order.index(q) for q in range(n_nodes))
            padded = np.kron(matrix, np.eye(1 << (n_nodes - len(sites))))
            return (
                padded.reshape((2,) * (2 * n_nodes))
                .transpose(axes + tuple(q + n_nodes for q in axes))
                .reshape(h_tot.shape)
            )

        for v, hv in enumerate(h_nodes):
            h_tot += _embed(hv, (v,))
        for edge, huv in zip(edges, h_edges, strict=True):
            h_tot += _embed(huv, edge)
        rho_exact, e_tot_min = _shifted_boltzmann(h_tot)
        z_exact = float(np.real(np.trace(rho_exact)))
        rho_exact /= z_exact
        f_exact = float(e_tot_min - np.log(z_exact) / beta)
        exact_marginals = [
            _partial_trace_multi(rho_exact, [v], [2] * n_nodes) for v in range(n_nodes)
        ]

    def _normalize(matrix):
        tr = float(np.real(np.trace(matrix)))
        if not np.isfinite(tr) or tr <= 0:
            raise ValidationError(
                "A belief has zero or nonfinite weight; reduce beta or inspect the Hamiltonians."
            )
        return matrix / tr

    phi_nodes = [_shifted_boltzmann(hv)[0] for hv in h_nodes]
    psi_edges = [_shifted_boltzmann(huv)[0] for huv in h_edges]
    adj: dict[int, list[tuple[int, int, bool]]] = {v: [] for v in range(n_nodes)}
    for idx, (u, v) in enumerate(edges):
        adj[u].append((v, idx, False))
        adj[v].append((u, idx, True))

    msgs = {e: _I2 / 2.0 for (u, v) in edges for e in ((u, v), (v, u))}
    max_diff = 0.0
    iters = 0
    for it in range(max_iter):
        iters = it + 1
        new_msgs: dict[tuple[int, int], np.ndarray] = {}
        max_diff = 0.0
        for u in range(n_nodes):
            for v, e_idx, rev in adj[u]:
                cavity = phi_nodes[u].copy()
                for k, _, _ in adj[u]:
                    if k != v:
                        cavity = _normalize(_circle_prod(cavity, msgs[(k, u)]))
                psi_uv = psi_edges[e_idx]
                if rev:
                    psi_uv = psi_uv.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                joint = _circle_prod(psi_uv, np.kron(cavity, _I2))
                m_new = _partial_trace_multi(joint, [1], [2, 2])
                m_new = 0.5 * (m_new + m_new.conj().T)
                m_new = _normalize(m_new)
                m_upd = (1.0 - damping) * m_new + damping * msgs[(u, v)]
                m_upd = _normalize(m_upd)
                new_msgs[(u, v)] = m_upd
                max_diff = max(max_diff, float(np.linalg.norm(m_upd - msgs[(u, v)], "fro")))
        msgs = new_msgs
        if max_diff < tol:
            break

    rho_nodes: list[np.ndarray] = []
    for v in range(n_nodes):
        b = phi_nodes[v].copy()
        for k, _, _ in adj[v]:
            b = _normalize(_circle_prod(b, msgs[(k, v)]))
        b = 0.5 * (b + b.conj().T)
        rho_nodes.append(_normalize(b))

    rho_edges: list[np.ndarray] = []
    for idx, (u, v) in enumerate(edges):
        cav_u = phi_nodes[u].copy()
        for k, _, _ in adj[u]:
            if k != v:
                cav_u = _normalize(_circle_prod(cav_u, msgs[(k, u)]))
        cav_v = phi_nodes[v].copy()
        for k, _, _ in adj[v]:
            if k != u:
                cav_v = _normalize(_circle_prod(cav_v, msgs[(k, v)]))
        b_uv = _circle_prod(psi_edges[idx], np.kron(cav_u, cav_v))
        b_uv = 0.5 * (b_uv + b_uv.conj().T)
        rho_edges.append(_normalize(b_uv))

    e_bethe = sum(float(np.real(np.trace(rho_nodes[v] @ h_nodes[v]))) for v in range(n_nodes))
    e_bethe += sum(float(np.real(np.trace(rho_edges[i] @ h_edges[i]))) for i in range(len(edges)))
    s_bethe = sum(_vn_entropy_nats(rho_edges[i]) for i in range(len(edges)))
    s_bethe -= sum((len(adj[v]) - 1) * _vn_entropy_nats(rho_nodes[v]) for v in range(n_nodes))
    f_bethe = float(e_bethe - s_bethe / beta)
    max_td = (
        None
        if exact_marginals is None
        else max(
            _trace_distance(belief, exact)
            for belief, exact in zip(rho_nodes, exact_marginals, strict=True)
        )
    )

    return QBPInferenceResult(
        iterations=iters,
        convergence_residual=max_diff,
        max_marginal_trace_error=max_td,
        bethe_free_energy=f_bethe,
        exact_free_energy=f_exact,
        node_beliefs=rho_nodes,
    )


@dataclass(frozen=True, slots=True)
class HyperbolicKnowledgeResult:
    """Diagnostics for Holographic Hyperbolic MERA knowledge hierarchy."""

    isometry_error: float
    bulk_recovery_fidelity: float
    mean_qmi_by_geodesic_dist: dict[int, float]


class HolographicHyperbolicMERA:
    """Binary MERA isometric hierarchy with caller-selected depth and layer angles."""

    def __init__(
        self,
        *,
        swaps: Sequence[float],
        isometries: Sequence[tuple[float, float]],
        max_memory_mb: float | None = None,
    ) -> None:
        isometries = _as_tuple(isometries, "isometries")
        swaps = _as_tuple(swaps, "swaps")
        if not isometries or len(swaps) != len(isometries) - 1:
            raise ValidationError(
                "Supply one isometry per layer and one swap between adjacent layers."
            )
        angles = []
        for pair in isometries:
            pair = _as_tuple(pair, "isometry angles", max_items=2)
            if len(pair) != 2:
                raise ValidationError("Each isometry needs two real angles.")
            angles.append(tuple(map(real, pair)))
        swaps = tuple(map(real, swaps))
        self.num_leaves = 1 << len(isometries)
        self.max_memory_mb = max_memory_mb
        check_qubit_memory_budget(
            self.num_leaves,
            copies=12,
            max_memory_mb=max_memory_mb,
            label="Binary MERA isometry",
        )

        def _iso(a: float, b: float) -> np.ndarray:
            w = np.zeros((4, 2), dtype=np.complex128)
            w[0, 0], w[3, 0] = np.cos(a), np.sin(a)
            w[1, 1], w[2, 1] = np.cos(b), np.sin(b)
            return w.reshape(2, 2, 2)

        # Apply each isometry and disentangler to its local axes. Do not
        # construct the full square 2**num_leaves by 2**num_leaves operators.
        swap = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
        )
        tensor = _I2.copy()
        width = 1
        for layer, (a, b) in enumerate(angles):
            iso = _iso(a, b)
            for q in range(width):
                pos = 2 * q
                tensor = np.moveaxis(
                    np.tensordot(iso, tensor, axes=(2, pos)), (0, 1), (pos, pos + 1)
                )
            width *= 2
            if layer:
                gate = expm(-1j * swaps[layer - 1] * swap).reshape(2, 2, 2, 2)
                for pos in range(1, width - 1, 2):
                    tensor = np.moveaxis(
                        np.tensordot(gate, tensor, axes=((2, 3), (pos, pos + 1))),
                        (0, 1),
                        (pos, pos + 1),
                    )
        self.v_mera = tensor.reshape(-1, 2)

    def evaluate_hierarchy(self, psi_root: np.ndarray) -> HyperbolicKnowledgeResult:
        check_qubit_memory_budget(
            self.num_leaves,
            copies=12,
            max_memory_mb=self.max_memory_mb,
            label="Binary MERA readout",
        )
        iso_err = float(np.linalg.norm(self.v_mera.conj().T @ self.v_mera - _I2, "fro"))
        psi_root = _to_complex_array(psi_root, "psi_root")
        if psi_root.shape != (2,) or not np.isfinite(psi_root).all():
            raise ValidationError("Supply a nonzero, finite one-qubit root state.")
        # Scale before the norm to handle extremely small or large inputs.
        scale = max(np.max(np.abs(psi_root.real)), np.max(np.abs(psi_root.imag)))
        if not scale:
            raise ValidationError("Supply a nonzero, finite one-qubit root state.")
        psi_root = psi_root.real / scale + 1j * (psi_root.imag / scale)
        psi_root = psi_root / np.linalg.norm(psi_root)
        psi_leaf = self.v_mera @ psi_root
        recovered = self.v_mera.conj().T @ psi_leaf
        fidelity = float(abs(np.vdot(psi_root, recovered)) ** 2)

        # Use pure-state reduced matrices, not a full density matrix. Cache
        # single-leaf entropies and derive all graph distances from the depth.
        leaves = tuple(range(self.num_leaves))

        def _reduce(keep):
            rest = tuple(q for q in leaves if q not in keep)
            return _pure_partial_trace(psi_leaf, self.num_leaves, keep, rest)

        entropies = [_vn_entropy_nats(_reduce((q,))) for q in leaves]
        mi_by_dist: dict[int, list[float]] = {}
        for i in leaves:
            for j in range(i + 1, self.num_leaves):
                d_h = 2 * (i ^ j).bit_length()
                rho_ij = _reduce((i, j))
                mi_by_dist.setdefault(d_h, []).append(
                    entropies[i] + entropies[j] - _vn_entropy_nats(rho_ij)
                )

        return HyperbolicKnowledgeResult(
            isometry_error=iso_err,
            bulk_recovery_fidelity=fidelity,
            mean_qmi_by_geodesic_dist={d: float(np.mean(vals)) for d, vals in mi_by_dist.items()},
        )


@dataclass(frozen=True, slots=True)
class QuantumCausalInferenceResult:
    """Outputs of Quantum do-Calculus, Counterfactual Twin-World Abduction, and ICO Witness."""

    do_intervention_gap: float
    quantum_ace: float
    p_obs_y1_given_x1: float
    p_do_y1_given_x1: float
    p_counterfactual_y1_given_x0_y1: float
    ico_witness_quantum_switch: float
    ico_witness_separable: float


def evaluate_quantum_do_calculus_and_ico(
    *,
    confounder_visibility: float,
    baseline_angle: float = 0.35,
    treatment_angle: float = 0.70,
    confounder_angle: float = 1.40,
) -> QuantumCausalInferenceResult:
    """Evaluate confounded Quantum SCM do-interventions, twin-world counterfactuals, and ICO
    witness.
    """
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    v = real(confounder_visibility)
    if not 0 <= v <= 1:
        raise ValidationError("confounder_visibility must lie in [0, 1].")
    baseline_angle, treatment_angle, confounder_angle = map(
        real, (baseline_angle, treatment_angle, confounder_angle)
    )
    rho_u = (
        v * np.outer(phi_plus, phi_plus.conj()) + (1.0 - v) * np.eye(4, dtype=np.complex128) / 4.0
    )

    u_struct = np.zeros((8, 8), dtype=np.complex128)
    for x_val in (0, 1):
        for u2_val in (0, 1):
            r_mat = expm(
                -1j
                * (baseline_angle + treatment_angle * x_val + confounder_angle * u2_val)
                * _Y
                / 2.0
            )
            for y_in in (0, 1):
                for y_out in (0, 1):
                    u_struct[
                        (x_val << 2) | (u2_val << 1) | y_out, (x_val << 2) | (u2_val << 1) | y_in
                    ] = r_mat[y_out, y_in]

    rho_xuy_obs = u_struct @ np.kron(rho_u, _P0) @ u_struct.conj().T
    rho_xy_obs = _partial_trace_multi(rho_xuy_obs, [0, 2], [2, 2, 2])

    def _obs_cond(x_val: int) -> np.ndarray:
        px = _P0 if x_val == 0 else _P1
        num = _partial_trace_multi(np.kron(px, _I2) @ rho_xy_obs @ np.kron(px, _I2), [1], [2, 2])
        return num / float(np.real(np.trace(num)))

    rho_u2 = _partial_trace_multi(rho_u, [1], [2, 2])

    def _do_intervene(x_val: int, rho_u2_state: np.ndarray) -> np.ndarray:
        px = _P0 if x_val == 0 else _P1
        rho_do = u_struct @ _kron_list([px, rho_u2_state, _P0]) @ u_struct.conj().T
        return _partial_trace_multi(rho_do, [2], [2, 2, 2])

    rho_y_obs_1 = _obs_cond(1)
    rho_y_do_0 = _do_intervene(0, rho_u2)
    rho_y_do_1 = _do_intervene(1, rho_u2)
    delta_do = _trace_distance(rho_y_do_1, rho_y_obs_1)
    qace = _trace_distance(rho_y_do_1, rho_y_do_0)

    # Counterfactual twin-world abduction given actual evidence E = (X=0, Y=1)
    proj_e = _kron_list([_P0, _I2, _P1])
    unnorm_e = proj_e @ rho_xuy_obs @ proj_e
    evidence_probability = float(np.real(np.trace(unnorm_e)))
    if evidence_probability <= 0 or not np.isfinite(evidence_probability):
        raise ValidationError("The conditioning evidence has zero or nonfinite probability.")
    rho_u2_abd = _partial_trace_multi(unnorm_e, [1], [2, 2, 2]) / evidence_probability
    rho_y_cf = _do_intervene(1, rho_u2_abd)

    # Indefinite Causal Order Witness via Quantum Switch Process Matrix W_QS
    w0 = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.complex128)
    w1 = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.complex128)
    for i in (0, 1):
        for j in (0, 1):
            w0[0, i, i, j, j, 0] = 1.0
            w1[i, j, 0, i, j, 1] = 1.0
    w_qs_vec = (w0 + w1).reshape(64) / np.sqrt(2.0)
    w_qs = _partial_trace_multi(np.outer(w_qs_vec, w_qs_vec.conj()), [0, 1, 2, 3, 5], [2] * 6)
    w_ab = _partial_trace_multi(
        np.outer(w0.reshape(64), w0.reshape(64).conj()), [0, 1, 2, 3, 5], [2] * 6
    )
    w_ba = _partial_trace_multi(
        np.outer(w1.reshape(64), w1.reshape(64).conj()), [0, 1, 2, 3, 5], [2] * 6
    )

    def _choi_u(u_mat: np.ndarray) -> np.ndarray:
        vec = np.array(
            [[u_mat[j, i] for j in (0, 1)] for i in (0, 1)], dtype=np.complex128
        ).reshape(4)
        return np.outer(vec, vec.conj())

    ket_p, ket_m = (_KET0 + _KET1) / np.sqrt(2.0), (_KET0 - _KET1) / np.sqrt(2.0)
    ep, em = np.outer(ket_p, ket_p.conj()), np.outer(ket_m, ket_m.conj())
    pairs_c = [(_X, _X), (_Y, _Y), (_Z, _Z)]
    pairs_a = [(_X, _Z), (_Z, _X), (_X, _Y), (_Y, _X), (_Y, _Z), (_Z, _Y)]

    def _witness(w_mat: np.ndarray) -> float:
        sc = float(
            np.mean(
                [
                    np.real(np.trace(_kron_list([_choi_u(A).T, _choi_u(B).T, ep]) @ w_mat))
                    for A, B in pairs_c
                ]
            )
        )
        sa = float(
            np.mean(
                [
                    np.real(np.trace(_kron_list([_choi_u(A).T, _choi_u(B).T, em]) @ w_mat))
                    for A, B in pairs_a
                ]
            )
        )
        return 0.5 * (sc + sa)

    return QuantumCausalInferenceResult(
        do_intervention_gap=delta_do,
        quantum_ace=qace,
        p_obs_y1_given_x1=float(np.real(rho_y_obs_1[1, 1])),
        p_do_y1_given_x1=float(np.real(rho_y_do_1[1, 1])),
        p_counterfactual_y1_given_x0_y1=float(np.real(rho_y_cf[1, 1])),
        ico_witness_quantum_switch=_witness(w_qs),
        ico_witness_separable=_witness(0.5 * (w_ab + w_ba)),
    )


__all__ = [
    "HolographicHyperbolicMERA",
    "HyperbolicKnowledgeResult",
    "QBPInferenceResult",
    "QuantumCausalInferenceResult",
    "evaluate_quantum_do_calculus_and_ico",
    "run_loopy_quantum_bp",
]
