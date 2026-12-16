"""HQ-QID v11.0 Genesis — KCBS-Contextual Paraconsistent Hypergraph Reasoner.

Implements:
- Exact C^3 KCBS pentagram 5-projector construction reaching the Lovasz theta quantum optimum
  sqrt(5) ~ 2.23606798 strictly above the classical non-contextual bound 2.0.
- Pure-NumPy sheaf-theoretic gluing inconsistency residuals (Delta_sheaf_2, Delta_sheaf_1),
  contextual fraction CF = 2*sqrt(5) - 4 ~ 0.472136, and projector overlap energy S_2.
- Paraconsistent non-explosion encoding: contradictory beliefs (A, not A) live in incompatible
  measurement contexts on H_ctx (+) H_iso so unrelated beliefs in H_iso suffer exact zero
  explosion leakage (non_explosion_score == 1.0) under one-shot Luders-Born inference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _herm(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.conj().T)


@dataclass(frozen=True, slots=True)
class KCBSGeometry:
    """Exact rank-1 KCBS pentagram projectors in C^3."""

    rays: np.ndarray
    projectors: np.ndarray
    witness: np.ndarray
    optimal_state: np.ndarray
    classical_bound: float
    quantum_bound: float
    nosignaling_bound: float


@dataclass(frozen=True, slots=True)
class SheafInconsistencyReport:
    """Sheaf-theoretic contextuality and gluing obstruction metrics."""

    kcbs_value: float
    classical_bound: float
    lovasz_theta_bound: float
    violation_margin: float
    contextual_fraction: float
    sheaf_l2_residual: float
    sheaf_l1_residual: float
    overlap_energy_s2: float
    is_contextual: bool


@dataclass(frozen=True, slots=True)
class ParaconsistentInferenceResult:
    """Output of context-adaptive one-shot Born-rule inference."""

    context_id: int
    belief_probs: dict[str, float]
    dialetheic_triplets: dict[str, tuple[float, float, float]]
    explosion_leakage: float
    non_explosion_score: float
    updated_rho: np.ndarray


def build_kcbs_pentagram(dtype: np.dtype = np.complex128) -> KCBSGeometry:
    """Construct exact C^3 KCBS umbrella rays, rank-1 projectors, and W_KCBS."""
    cos_t = 5.0 ** (-0.25)
    sin_t = np.sqrt(1.0 - 5.0 ** (-0.5))
    rays = np.zeros((5, 3), dtype=dtype)
    projs = np.zeros((5, 3, 3), dtype=dtype)
    for i in range(5):
        phi = 4.0 * np.pi * i / 5.0
        v = np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], dtype=dtype)
        rays[i] = v
        projs[i] = np.outer(v, v.conj())
    witness = np.sum(projs, axis=0)
    opt_state = np.array([0.0, 0.0, 1.0], dtype=dtype)
    return KCBSGeometry(
        rays=rays,
        projectors=projs,
        witness=witness,
        optimal_state=opt_state,
        classical_bound=2.0,
        quantum_bound=float(np.sqrt(5.0)),
        nosignaling_bound=2.5,
    )


def compute_lovasz_theta_c5(projectors: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact quantum optimum lambda_max(sum P_i) and optimal handle state |psi*>."""
    w = _herm(np.sum(projectors, axis=0))
    evals, evecs = np.linalg.eigh(w)
    idx = int(np.argmax(evals))
    return float(evals[idx]), evecs[:, idx]


def build_exclusivity_incidence_matrix(
    num_vertices: int,
    contexts: Sequence[tuple[int, ...]],
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Enumerate independent sets (global sections) and build sheaf incidence matrix M."""
    adj: dict[int, set[int]] = {v: set() for v in range(num_vertices)}
    for ctx in contexts:
        for i in range(len(ctx)):
            for j in range(i + 1, len(ctx)):
                adj[ctx[i]].add(ctx[j])
                adj[ctx[j]].add(ctx[i])

    # Enumerate all independent sets (including empty set)
    ind_sets: list[tuple[int, ...]] = []
    for mask in range(1 << num_vertices):
        verts = [v for v in range(num_vertices) if (mask >> v) & 1]
        ok = True
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                if verts[j] in adj[verts[i]]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            ind_sets.append(tuple(verts))

    # Each context C_k has |C_k| + 1 outcomes: none, or each single v in C_k
    rows: list[list[float]] = []
    for ctx in contexts:
        ctx_set = set(ctx)
        # Outcome (0, ..., 0): no vertex in ctx is selected
        rows.append([1.0 if not (ctx_set & set(s)) else 0.0 for s in ind_sets])
        for v in ctx:
            rows.append([1.0 if v in s else 0.0 for s in ind_sets])
    return np.asarray(rows, dtype=np.float64), ind_sets


def project_simplex_l2(v: np.ndarray) -> np.ndarray:
    """Pure-NumPy O(n log n) Euclidean projection onto the probability simplex."""
    x = np.asarray(v, dtype=np.float64).ravel()
    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, x.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho_idx = int(np.max(np.where(cond)[0]))
    theta = float(cssv[rho_idx] / (rho_idx + 1.0))
    return np.maximum(x - theta, 0.0)


def compute_sheaf_inconsistency(
    rho: np.ndarray,
    projectors: np.ndarray,
    contexts: Sequence[tuple[int, ...]],
    max_iter: int = 2000,
    tol: float = 1e-12,
) -> SheafInconsistencyReport:
    """Compute KCBS sum, CF, L2/L1 sheaf gluing residuals, and overlap energy S_2 in pure NumPy."""
    rho_h = _herm(rho)
    n_v = projectors.shape[0]
    d = rho_h.shape[0]
    p_vals = np.array(
        [float(np.real(np.trace(rho_h @ projectors[i]))) for i in range(n_v)], dtype=np.float64
    )
    kcbs_val = float(np.sum(p_vals))
    lovasz, _ = compute_lovasz_theta_c5(projectors)
    classical_bound = 2.0

    # Empirical section vector e
    e_list: list[float] = []
    for ctx in contexts:
        p_ctx = [float(np.clip(p_vals[v], 0.0, 1.0)) for v in ctx]
        p_none = max(0.0, 1.0 - sum(p_ctx))
        e_list.append(p_none)
        e_list.extend(p_ctx)
    e_vec = np.asarray(e_list, dtype=np.float64)

    m_mat, _ = build_exclusivity_incidence_matrix(n_v, contexts)
    n_sec = m_mat.shape[1]
    # Accelerated projected gradient descent onto simplex for min_w ||M w - e||_2^2
    l_lip = float(np.linalg.norm(m_mat, ord=2) ** 2)
    step = 1.0 / max(l_lip, 1e-12)
    w = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
    y = w.copy()
    t_k = 1.0
    for _ in range(max_iter):
        grad = m_mat.T @ (m_mat @ y - e_vec)
        w_next = project_simplex_l2(y - step * grad)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
        y = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
        if float(np.linalg.norm(w_next - w)) < tol:
            w = w_next
            break
        w = w_next
        t_k = t_next

    res_vec = m_mat @ w - e_vec
    l2_res = float(np.linalg.norm(res_vec, ord=2))
    l1_res = float(np.linalg.norm(res_vec, ord=1))

    # Contextual fraction for C_5 exclusivity scenario: CF = max(0, 2 * (sum p_i - 2))
    cf = float(np.clip(2.0 * (kcbs_val - classical_bound), 0.0, 1.0))

    # Projector overlap energy S_2 = -log2(sum_{i,j} (1/d) Tr[(P_i P_j)^2] / normalization)
    t_mat = np.zeros((n_v, n_v), dtype=np.float64)
    for i in range(n_v):
        for j in range(n_v):
            prod = projectors[i] @ projectors[j]
            t_mat[i, j] = float(np.real(np.trace(prod @ prod))) / float(d)
    t_sum = float(np.sum(t_mat))
    # Normalized configurational overlap energy across incompatible pairs
    p_norm = t_mat / max(t_sum, 1e-15)
    s2 = float(-np.log2(max(float(np.sum(p_norm**2)), 1e-15)))

    return SheafInconsistencyReport(
        kcbs_value=kcbs_val,
        classical_bound=classical_bound,
        lovasz_theta_bound=lovasz,
        violation_margin=max(0.0, kcbs_val - classical_bound),
        contextual_fraction=cf,
        sheaf_l2_residual=l2_res,
        sheaf_l1_residual=l1_res,
        overlap_energy_s2=s2,
        is_contextual=bool(kcbs_val > classical_bound + 1e-9),
    )


class KCBSParaconsistentHyperReasoner:
    """KCBS-Contextual Paraconsistent Hypergraph Reasoner on H_ctx (C^3) (+) H_iso."""

    def __init__(self, isolated_dim: int = 2) -> None:
        self.kcbs = build_kcbs_pentagram()
        self.ctx_dim = 3
        self.iso_dim = int(isolated_dim)
        self.total_dim = self.ctx_dim + self.iso_dim
        self.contexts: tuple[tuple[int, int], ...] = tuple((i, (i + 1) % 5) for i in range(5))
        self._beliefs: dict[str, tuple[str, np.ndarray]] = {}
        # Register default 5 KCBS contextual beliefs
        for i in range(5):
            p_full = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
            p_full[:3, :3] = self.kcbs.projectors[i]
            self._beliefs[f"kcbs_{i}"] = ("contextual", p_full)
        # Register default isolated probe beliefs
        for j in range(self.iso_dim):
            p_iso = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
            p_iso[3 + j, 3 + j] = 1.0
            self._beliefs[f"iso_{j}"] = ("isolated", p_iso)

    def register_belief(self, name: str, projector: np.ndarray, sector: str = "contextual") -> None:
        self._beliefs[name] = (sector, _herm(np.asarray(projector, dtype=np.complex128)))

    def inject_contradiction(
        self,
        rho: np.ndarray,
        belief_a: str,
        belief_not_a: str,
        mixing_weight: float = 0.5,
    ) -> np.ndarray:
        """Encode contradictory beliefs across incompatible contexts without perturbing H_iso."""
        rho_h = _herm(rho)
        p_a = self._beliefs[belief_a][1]
        p_na = self._beliefs[belief_not_a][1]
        w = float(np.clip(mixing_weight, 0.0, 1.0))

        # Preserve isolated sector mass and state identically
        p_ctx = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
        p_ctx[:3, :3] = np.eye(3, dtype=np.complex128)
        p_iso = np.eye(self.total_dim, dtype=np.complex128) - p_ctx

        rho_iso = _herm(p_iso @ rho_h @ p_iso)
        ctx_mass = max(0.0, float(np.real(np.trace(p_ctx @ rho_h))))
        contra_ctx = w * (p_a / max(float(np.real(np.trace(p_a))), 1e-15)) + (1.0 - w) * (
            p_na / max(float(np.real(np.trace(p_na))), 1e-15)
        )
        out = _herm(ctx_mass * contra_ctx + rho_iso)
        return out / max(float(np.real(np.trace(out))), 1e-15)

    def infer_one_shot(
        self,
        rho: np.ndarray,
        context_id: int,
        evidence_weights: np.ndarray | None = None,
        unrelated_probes: Sequence[str] | None = None,
    ) -> ParaconsistentInferenceResult:
        """Context-adaptive one-shot Luders-Born inference certifying exact non-explosion."""
        rho_h = _herm(rho)
        ctx = self.contexts[int(context_id) % 5]
        p_u = self._beliefs[f"kcbs_{ctx[0]}"][1]
        p_v = self._beliefs[f"kcbs_{ctx[1]}"][1]
        p_ctx = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
        p_ctx[:3, :3] = np.eye(3, dtype=np.complex128)
        p_iso = np.eye(self.total_dim, dtype=np.complex128) - p_ctx
        p_none_ctx = _herm(p_ctx - p_u - p_v)

        probes = (
            list(unrelated_probes)
            if unrelated_probes is not None
            else [f"iso_{j}" for j in range(self.iso_dim)]
        )
        pre_iso = {
            name: float(np.real(np.trace(rho_h @ self._beliefs[name][1]))) for name in probes
        }

        if evidence_weights is None:
            alphas = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        else:
            alphas = np.maximum(np.asarray(evidence_weights, dtype=np.float64).ravel()[:3], 0.0)

        # Update strictly inside H_ctx while keeping H_iso mass & block strictly invariant
        ctx_mass = max(0.0, float(np.real(np.trace(p_ctx @ rho_h))))
        updated_ctx = (
            alphas[0] * (p_u @ rho_h @ p_u)
            + alphas[1] * (p_v @ rho_h @ p_v)
            + alphas[2] * (p_none_ctx @ rho_h @ p_none_ctx)
        )
        tr_ctx = float(np.real(np.trace(updated_ctx)))
        if tr_ctx > 1e-15:
            updated_ctx = (ctx_mass / tr_ctx) * updated_ctx
        else:
            updated_ctx = p_ctx @ rho_h @ p_ctx

        rho_iso = p_iso @ rho_h @ p_iso
        rho_new = _herm(updated_ctx + rho_iso)
        rho_new = rho_new / max(float(np.real(np.trace(rho_new))), 1e-15)

        belief_probs = {
            name: float(np.real(np.trace(rho_new @ proj)))
            for name, (_, proj) in self._beliefs.items()
        }
        dialetheic: dict[str, tuple[float, float, float]] = {}
        for name, (sec, proj) in self._beliefs.items():
            t_v = belief_probs[name]
            f_v = float(np.clip(1.0 - t_v, 0.0, 1.0))
            if sec == "contextual":
                # Maximum non-commutativity against all other contextual projectors
                u_v = max(
                    float(np.linalg.norm(proj @ p2 - p2 @ proj, ord="fro") / np.sqrt(2.0))
                    for _, (s2, p2) in self._beliefs.items()
                    if s2 == "contextual"
                )
            else:
                u_v = 0.0
            dialetheic[name] = (t_v, f_v, u_v)

        leak = max((abs(belief_probs[name] - pre_iso[name]) for name in probes), default=0.0)
        return ParaconsistentInferenceResult(
            context_id=int(context_id) % 5,
            belief_probs=belief_probs,
            dialetheic_triplets=dialetheic,
            explosion_leakage=float(leak),
            non_explosion_score=float(np.clip(1.0 - leak, 0.0, 1.0)),
            updated_rho=rho_new,
        )

    def audit_contextuality(self, rho: np.ndarray) -> SheafInconsistencyReport:
        """Evaluate KCBS violation, contextual fraction, and sheaf gluing obstruction on H_ctx."""
        rho_ctx = _herm(rho[:3, :3])
        tr = float(np.real(np.trace(rho_ctx)))
        if tr > 1e-15:
            rho_ctx = rho_ctx / tr
        return compute_sheaf_inconsistency(rho_ctx, self.kcbs.projectors, self.contexts)


__all__ = [
    "KCBSGeometry",
    "SheafInconsistencyReport",
    "ParaconsistentInferenceResult",
    "build_kcbs_pentagram",
    "compute_lovasz_theta_c5",
    "build_exclusivity_incidence_matrix",
    "project_simplex_l2",
    "compute_sheaf_inconsistency",
    "KCBSParaconsistentHyperReasoner",
]
