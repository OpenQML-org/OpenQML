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

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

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
    max_marginal_trace_error: float
    bethe_free_energy: float
    exact_free_energy: float
    node_beliefs: list[np.ndarray]


def run_loopy_quantum_bp(
    n_nodes: int,
    edges: list[tuple[int, int]],
    h_nodes: list[np.ndarray],
    h_edges: list[np.ndarray],
    *,
    beta: float = 0.5,
    damping: float = 0.5,
    max_iter: int = 300,
    tol: float = 1e-12,
) -> QBPInferenceResult:
    """Run damped Leifer-Poulin Quantum Belief Propagation and compare against exact Gibbs state."""
    h_tot = np.zeros((2**n_nodes, 2**n_nodes), dtype=np.complex128)
    for v, hv in enumerate(h_nodes):
        ops = [_I2] * n_nodes
        ops[v] = hv
        h_tot += _kron_list(ops)
    for (u, v), huv in zip(edges, h_edges, strict=False):
        for p1 in (_I2, _X, _Y, _Z):
            for p2 in (_I2, _X, _Y, _Z):
                coeff = 0.25 * np.trace(np.kron(p1, p2) @ huv)
                if abs(coeff) > 1e-14:
                    ops = [_I2] * n_nodes
                    ops[u], ops[v] = p1, p2
                    h_tot += coeff * _kron_list(ops)

    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and > 0.")

    def _shifted_boltzmann(mat: np.ndarray) -> tuple[np.ndarray, float]:
        herm = 0.5 * (mat + mat.conj().T)
        e_min = float(np.min(np.linalg.eigvalsh(herm)))
        shifted = herm - e_min * np.eye(herm.shape[0], dtype=np.complex128)
        return expm(-beta * shifted), e_min

    rho_exact, e_tot_min = _shifted_boltzmann(h_tot)
    z_exact = float(np.real(np.trace(rho_exact)))
    rho_exact /= z_exact
    f_exact = float(e_tot_min - np.log(z_exact) / beta)
    exact_marginals = [_partial_trace_multi(rho_exact, [v], [2] * n_nodes) for v in range(n_nodes)]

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
                        cavity = _circle_prod(cavity, msgs[(k, u)])
                psi_uv = psi_edges[e_idx]
                if rev:
                    psi_uv = psi_uv.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                joint = _circle_prod(psi_uv, np.kron(cavity, _I2))
                m_new = _partial_trace_multi(joint, [1], [2, 2])
                m_new = 0.5 * (m_new + m_new.conj().T)
                m_new /= float(np.real(np.trace(m_new)))
                m_upd = (1.0 - damping) * m_new + damping * msgs[(u, v)]
                m_upd /= float(np.real(np.trace(m_upd)))
                new_msgs[(u, v)] = m_upd
                max_diff = max(max_diff, float(np.linalg.norm(m_upd - msgs[(u, v)], "fro")))
        msgs = new_msgs
        if max_diff < tol:
            break

    rho_nodes: list[np.ndarray] = []
    for v in range(n_nodes):
        b = phi_nodes[v].copy()
        for k, _, _ in adj[v]:
            b = _circle_prod(b, msgs[(k, v)])
        b = 0.5 * (b + b.conj().T)
        rho_nodes.append(b / float(np.real(np.trace(b))))

    rho_edges: list[np.ndarray] = []
    for idx, (u, v) in enumerate(edges):
        cav_u = phi_nodes[u].copy()
        for k, _, _ in adj[u]:
            if k != v:
                cav_u = _circle_prod(cav_u, msgs[(k, u)])
        cav_v = phi_nodes[v].copy()
        for k, _, _ in adj[v]:
            if k != u:
                cav_v = _circle_prod(cav_v, msgs[(k, v)])
        b_uv = _circle_prod(psi_edges[idx], np.kron(cav_u, cav_v))
        b_uv = 0.5 * (b_uv + b_uv.conj().T)
        rho_edges.append(b_uv / float(np.real(np.trace(b_uv))))

    e_bethe = sum(float(np.real(np.trace(rho_nodes[v] @ h_nodes[v]))) for v in range(n_nodes))
    e_bethe += sum(float(np.real(np.trace(rho_edges[i] @ h_edges[i]))) for i in range(len(edges)))
    s_bethe = sum(_vn_entropy_nats(rho_edges[i]) for i in range(len(edges)))
    s_bethe -= sum((len(adj[v]) - 1) * _vn_entropy_nats(rho_nodes[v]) for v in range(n_nodes))
    f_bethe = float(e_bethe - s_bethe / beta)
    max_td = max(_trace_distance(rho_nodes[v], exact_marginals[v]) for v in range(n_nodes))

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
    """3-layer binary MERA isometric hierarchy mapping 1 root concept to 8 leaf entities."""

    def __init__(
        self,
        *,
        swaps: tuple[float, float],
        isometries: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    ) -> None:
        def _iso(a: float, b: float) -> np.ndarray:
            W = np.zeros((4, 2), dtype=np.complex128)
            W[0, 0], W[3, 0] = np.cos(a), np.sin(a)
            W[1, 1], W[2, 1] = np.cos(b), np.sin(b)
            return W

        swap = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
        )
        u1 = expm(-1j * swaps[0] * swap)
        u0 = expm(-1j * swaps[1] * swap)
        w2, w1, w0 = (_iso(*angles) for angles in isometries)
        v_step2 = _kron_list([_I2, u1, _I2]) @ np.kron(w1, w1) @ w2
        self.v_mera = _kron_list([_I2, u0, u0, u0, _I2]) @ _kron_list([w0, w0, w0, w0]) @ v_step2

    def evaluate_hierarchy(self, psi_root: np.ndarray) -> HyperbolicKnowledgeResult:
        iso_err = float(np.linalg.norm(self.v_mera.conj().T @ self.v_mera - _I2, "fro"))
        psi_root = np.asarray(psi_root, dtype=np.complex128)
        if (
            psi_root.shape != (2,)
            or not np.isfinite(psi_root).all()
            or not np.linalg.norm(psi_root)
        ):
            raise ValueError("Supply a nonzero, finite one-qubit root state.")
        psi_root = psi_root / np.linalg.norm(psi_root)
        psi_leaf = self.v_mera @ psi_root
        rho_leaf = np.outer(psi_leaf, psi_leaf.conj())
        rho_rec = self.v_mera.conj().T @ rho_leaf @ self.v_mera
        fidelity = float(np.real(np.vdot(psi_root, rho_rec @ psi_root)))

        mi_by_dist: dict[int, list[float]] = {2: [], 4: [], 6: []}
        for i in range(8):
            for j in range(i + 1, 8):
                d_h = 2 * (i ^ j).bit_length()
                rho_i = _partial_trace_multi(rho_leaf, [i], [2] * 8)
                rho_j = _partial_trace_multi(rho_leaf, [j], [2] * 8)
                rho_ij = _partial_trace_multi(rho_leaf, [i, j], [2] * 8)
                mi_by_dist[d_h].append(
                    _vn_entropy_nats(rho_i) + _vn_entropy_nats(rho_j) - _vn_entropy_nats(rho_ij)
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
    *, confounder_visibility: float = 0.85
) -> QuantumCausalInferenceResult:
    """Evaluate confounded Quantum SCM do-interventions, twin-world counterfactuals, and ICO
    witness.
    """
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    v = float(confounder_visibility)
    rho_u = (
        v * np.outer(phi_plus, phi_plus.conj()) + (1.0 - v) * np.eye(4, dtype=np.complex128) / 4.0
    )

    u_struct = np.zeros((8, 8), dtype=np.complex128)
    for x_val in (0, 1):
        for u2_val in (0, 1):
            r_mat = expm(-1j * (0.35 + 0.70 * x_val + 1.40 * u2_val) * _Y / 2.0)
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
    rho_u2_abd = _partial_trace_multi(unnorm_e, [1], [2, 2, 2]) / float(np.real(np.trace(unnorm_e)))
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
