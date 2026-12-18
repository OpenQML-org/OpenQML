"""HQ-QID v11.0 Genesis — Holographic AdS/CFT Bulk-Boundary Cognition & Modular-Flow Abstraction.

Implements Entanglement-Wedge Semantic Reconstruction & Modular-Flow Concept Abstraction:
- Exact HaPPY [[5, 1, 3]] perfect-tensor holographic code and Haar-isometric RTN trees.
- Exact Petz & Twirled Petz entanglement-wedge erasure recovery certifying the JRSWW bound
  F(rho_bulk, R(N_A(rho_bulk))) >= exp(-Delta D).
- Discrete Ryu-Takayanagi / Quantum Extremal Surface (QES) entropy analysis.
- Tomita-Takesaki modular flow sigma_s(O_A) = exp(-i s K_A) O_A exp(+i s K_A) with exact KMS
  analyticity and zero-frequency centralizer concept abstraction without classical autoencoders.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

ArrayC = np.ndarray
ArrayF = np.ndarray


def _herm(a: ArrayC) -> ArrayC:
    return 0.5 * (a + a.conj().T)


def partial_trace(rho: ArrayC, dims: Sequence[int], keep: Sequence[int]) -> ArrayC:
    """Exact tensor-reshaping partial trace over arbitrary subsystem partitions."""
    dims_list = [int(d) for d in dims]
    n = len(dims_list)
    keep_list = sorted(int(k) for k in keep)
    trace_out = [i for i in range(n) if i not in keep_list]
    reshaped = rho.reshape(*(dims_list + dims_list))
    # Pair traced axes from highest to lowest
    for offset, ax in enumerate(reversed(trace_out)):
        cur_n = n - offset
        reshaped = np.trace(reshaped, axis1=ax, axis2=ax + cur_n)
    d_keep = int(np.prod([dims_list[k] for k in keep_list])) if keep_list else 1
    return _herm(reshaped.reshape(d_keep, d_keep))


def von_neumann_entropy(rho: ArrayC, tol: float = 1e-14) -> float:
    """Exact natural-log von Neumann entropy S(rho) = -Tr(rho ln rho)."""
    evals = np.linalg.eigvalsh(_herm(rho))
    pos = evals[evals > tol]
    return float(-np.sum(pos * np.log(pos)))


def quantum_relative_entropy(rho: ArrayC, sigma: ArrayC, tol: float = 1e-14) -> float:
    """Natural-log quantum relative entropy D(rho || sigma) = Tr[rho (ln rho - ln sigma)]."""
    rho_h = _herm(rho)
    er, ur = np.linalg.eigh(rho_h)
    es, us = np.linalg.eigh(_herm(sigma))
    pos_r = er > tol
    if not np.any(pos_r):
        return 0.0
    r_pos = er[pos_r]
    overlap_sq = np.abs(ur[:, pos_r].conj().T @ us) ** 2
    null_s = es <= tol
    if np.any(null_s) and float(np.dot(r_pos, np.sum(overlap_sq[:, null_s], axis=1))) > max(
        tol, 1e-12
    ):
        return float("inf")
    pos_s = ~null_s
    s_term = float(np.sum(r_pos * np.log(r_pos)))
    cross = float(np.dot(r_pos, overlap_sq[:, pos_s] @ np.log(es[pos_s])))
    return float(max(0.0, s_term - cross))


def matrix_power_psd(mat: ArrayC, power: complex, tol: float = 1e-12) -> ArrayC:
    """Matrix power on the positive support of a Hermitian PSD operator."""
    evals, evecs = np.linalg.eigh(_herm(mat))
    powered = np.where(
        evals > tol, np.power(np.maximum(evals, tol).astype(np.complex128), power), 0.0
    )
    return (evecs * powered) @ evecs.conj().T


def uhlmann_fidelity(rho: ArrayC, tau: ArrayC) -> float:
    """Exact Uhlmann fidelity F(rho, tau) = (Tr sqrt(sqrt(rho) tau sqrt(rho)))^2 in [0, 1]."""
    sr = matrix_power_psd(rho, 0.5)
    mid = _herm(sr @ _herm(tau) @ sr)
    evals = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    return float(np.clip(np.sum(np.sqrt(evals)) ** 2, 0.0, 1.0))


def _happy_513_isometry() -> ArrayC:
    """Exact 32x2 isometry of the [[5,1,3]] perfect-tensor pentagon stabilizer code."""
    i2 = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis = {"I": i2, "X": x, "Z": z}

    def _op(word: str) -> ArrayC:
        m = paulis[word[0]]
        for ch in word[1:]:
            m = np.kron(m, paulis[ch])
        return m

    gens = [_op("XZZXI"), _op("IXZZX"), _op("XIXZZ"), _op("ZXIXZ")]
    proj = np.eye(32, dtype=np.complex128)
    for g in gens:
        proj = proj @ (0.5 * (np.eye(32, dtype=np.complex128) + g))
    z_log = _op("ZZZZZ")
    # Simultaneous eigenstates of proj (eigenvalue 1) and z_log (+1 -> |0_L>, -1 -> |1_L>)
    p0 = _herm(proj @ (0.5 * (np.eye(32) + z_log)) @ proj)
    p1 = _herm(proj @ (0.5 * (np.eye(32) - z_log)) @ proj)
    e0, v0 = np.linalg.eigh(p0)
    e1, v1 = np.linalg.eigh(p1)
    ket0 = v0[:, int(np.argmax(e0))]
    ket1 = v1[:, int(np.argmax(e1))]
    # Enforce X_L |0_L> = |1_L> phase alignment
    x_log = _op("XXXXX")
    ket1 = x_log @ ket0
    ket0 = ket0 / np.linalg.norm(ket0)
    ket1 = ket1 / np.linalg.norm(ket1)
    return np.column_stack([ket0, ket1])


def _haar_isometry(d_out: int, d_in: int, rng: np.random.Generator) -> ArrayC:
    z = rng.standard_normal((d_out, d_in)) + 1j * rng.standard_normal((d_out, d_in))
    q, r = np.linalg.qr(z, mode="reduced")
    diag_r = np.diag(r)
    phases = np.where(np.abs(diag_r) > 1e-15, diag_r / np.abs(diag_r), 1.0)
    return q * phases[None, :]


@dataclass(frozen=True, slots=True)
class HolographicCodeConfig:
    """Configuration for exact HaPPY [[5,1,3]] or Haar-random isometric RTN codes."""

    code_type: Literal["happy_513", "haar_rtn_tree"] = "happy_513"
    local_dim: int = 2
    num_boundary_sites: int = 5
    num_bulk_sites: int = 1
    tree_branching: int = 2
    tree_depth: int = 2
    seed: int = 42


@dataclass(frozen=True, slots=True)
class WedgeRecoveryReport:
    """Diagnostics for entanglement-wedge bulk recovery from surviving boundary A."""

    region_A: tuple[int, ...]
    erased_A_bar: tuple[int, ...]
    rho_bulk_recovered: ArrayC
    uhlmann_fidelity: float
    trace_distance: float
    relative_entropy_drop: float
    jrsww_lower_bound: float
    method: Literal["petz", "twirled_petz"]


@dataclass(frozen=True, slots=True)
class QESAnalysisResult:
    """Discrete Ryu-Takayanagi & Quantum Extremal Surface entropy analysis."""

    region_A: tuple[int, ...]
    exact_von_neumann_entropy: float
    qes_generalized_entropy: float
    minimal_cut_edges: tuple[tuple[int, int], ...]
    bulk_wedge_nodes: tuple[int, ...]
    rt_gap: float


@dataclass(frozen=True, slots=True)
class ModularSpectralDecomposition:
    """Multi-scale conceptual operator decomposition under Tomita-Takesaki modular flow."""

    modular_hamiltonian: ArrayC
    eigenvalues_rho: ArrayF
    modular_energies: ArrayF
    invariant_operator: ArrayC
    band_operators: dict[str, ArrayC]
    band_frobenius_energy: dict[str, float]


class HolographicIsometryCode:
    """Constructs exact HaPPY [[5,1,3]] or Haar-random isometric tensor-network codes."""

    def __init__(self, config: HolographicCodeConfig = HolographicCodeConfig()) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        if config.code_type == "happy_513":
            self.n_bdy = 5
            self.n_bulk = 1
            self.local_dim = 2
            self._V = _happy_513_isometry()
            self._edges = [(0, j + 1, 2) for j in range(5)]
        else:
            b = int(config.tree_branching)
            depth = int(config.tree_depth)
            d = int(config.local_dim)
            self.local_dim = d
            self.n_bdy = b**depth
            self.n_bulk = 1
            # Compose radial isometric tree layers
            v = _haar_isometry(d**b, d, self._rng)
            cur_sites = b
            edges: list[tuple[int, int, int]] = [(0, j + 1, d) for j in range(b)]
            node_id = b + 1
            for _ in range(1, depth):
                layer_ops = [_haar_isometry(d**b, d, self._rng) for _ in range(cur_sites)]
                layer = layer_ops[0]
                for op in layer_ops[1:]:
                    layer = np.kron(layer, op)
                v = layer @ v
                parent_start = node_id - cur_sites
                for p_off in range(cur_sites):
                    for _c in range(b):
                        edges.append((parent_start + p_off, node_id, d))
                        node_id += 1
                cur_sites *= b
            self._V = v
            self._edges = edges
        self.d_bdy, self.d_bulk = self._V.shape
        self._proj = _herm(self._V @ self._V.conj().T)

    @property
    def isometry(self) -> ArrayC:
        return self._V

    @property
    def code_projector(self) -> ArrayC:
        return self._proj

    @property
    def graph_edges(self) -> list[tuple[int, int, int]]:
        return list(self._edges)

    def encode_state(self, rho_bulk: ArrayC) -> ArrayC:
        """Map bulk density matrix rho_bulk -> V rho_bulk V^dagger."""
        return _herm(self._V @ rho_bulk @ self._V.conj().T)

    def abstract_to_bulk(self, rho_bdy: ArrayC) -> tuple[ArrayC, float]:
        """Project boundary token state into bulk code subspace."""
        raw = _herm(self._V.conj().T @ rho_bdy @ self._V)
        prob = float(np.real(np.trace(raw)))
        if prob <= 1e-15:
            return np.eye(self.d_bulk, dtype=np.complex128) / float(self.d_bulk), 0.0
        return raw / prob, prob

    def boundary_erasure_channel(self, rho_bulk: ArrayC, region_A: Sequence[int]) -> ArrayC:
        """Compute N_A(rho_bulk) = Tr_{A_bar}(V rho_bulk V^dagger)."""
        rho_bdy = self.encode_state(rho_bulk)
        dims = [self.local_dim] * self.n_bdy
        return partial_trace(rho_bdy, dims, keep=region_A)

    def adjoint_erasure_channel(self, op_A: ArrayC, region_A: Sequence[int]) -> ArrayC:
        """Compute N_A^dagger(op_A) = V^dagger (op_A otimes I_{A_bar}) V."""
        keep = sorted(int(i) for i in region_A)
        erased = [i for i in range(self.n_bdy) if i not in keep]
        d = self.local_dim
        d_a = d ** len(keep)
        d_bar = d ** len(erased)
        # Embed op_A on keep axes and identity on erased axes
        op_full = np.kron(op_A.reshape(d_a, d_a), np.eye(d_bar, dtype=np.complex128))
        perm = keep + erased
        inv_perm = [0] * self.n_bdy
        for pos, site in enumerate(perm):
            inv_perm[site] = pos
        shape_t = [d] * (2 * self.n_bdy)
        t = op_full.reshape(*shape_t)
        axes = inv_perm + [i + self.n_bdy for i in inv_perm]
        op_reordered = np.transpose(t, axes).reshape(self.d_bdy, self.d_bdy)
        return self._V.conj().T @ op_reordered @ self._V


class EntanglementWedgeReconstructor:
    """Exact Petz and Twirled Petz bulk recovery from surviving boundary wedge A."""

    def __init__(
        self,
        code: HolographicIsometryCode,
        reference_state: ArrayC | None = None,
        support_tol: float = 1e-12,
    ) -> None:
        self.code = code
        self.tol = float(support_tol)
        if reference_state is None:
            self.sigma = np.eye(code.d_bulk, dtype=np.complex128) / float(code.d_bulk)
        else:
            self.sigma = _herm(reference_state)

    def petz_recover(self, rho_A: ArrayC, region_A: Sequence[int]) -> ArrayC:
        omega_a = self.code.boundary_erasure_channel(self.sigma, region_A)
        om_mhalf = matrix_power_psd(omega_a, -0.5, tol=self.tol)
        sig_half = matrix_power_psd(self.sigma, 0.5, tol=self.tol)
        inner = self.code.adjoint_erasure_channel(om_mhalf @ rho_A @ om_mhalf, region_A)
        out = _herm(sig_half @ inner @ sig_half)
        tr = float(np.real(np.trace(out)))
        return out / tr if tr > 1e-15 else out

    def twirled_petz_recover(
        self,
        rho_A: ArrayC,
        region_A: Sequence[int],
        t_max: float = 6.0,
        num_quad_nodes: int = 65,
    ) -> ArrayC:
        omega_a = self.code.boundary_erasure_channel(self.sigma, region_A)
        t_grid = np.linspace(-t_max, t_max, int(num_quad_nodes))
        dt = float(t_grid[1] - t_grid[0]) if len(t_grid) > 1 else 1.0
        beta0 = np.pi / (2.0 * (np.cosh(np.pi * t_grid) + 1.0))
        weights = beta0 * dt
        weights = weights / float(np.sum(weights))

        acc = np.zeros((self.code.d_bulk, self.code.d_bulk), dtype=np.complex128)
        for t_val, w in zip(t_grid, weights, strict=False):
            om_l = matrix_power_psd(omega_a, -0.5 * (1.0 + 1j * t_val), tol=self.tol)
            om_r = matrix_power_psd(omega_a, -0.5 * (1.0 - 1j * t_val), tol=self.tol)
            sg_l = matrix_power_psd(self.sigma, 0.5 * (1.0 + 1j * t_val), tol=self.tol)
            sg_r = matrix_power_psd(self.sigma, 0.5 * (1.0 - 1j * t_val), tol=self.tol)
            inner = self.code.adjoint_erasure_channel(om_l @ rho_A @ om_r, region_A)
            acc += float(w) * (sg_l @ inner @ sg_r)
        out = _herm(acc)
        tr = float(np.real(np.trace(out)))
        return out / tr if tr > 1e-15 else out

    def evaluate_erasure_recovery(
        self,
        rho_bulk: ArrayC,
        region_A: Sequence[int],
        method: Literal["petz", "twirled_petz"] = "twirled_petz",
    ) -> WedgeRecoveryReport:
        keep = tuple(sorted(int(i) for i in region_A))
        erased = tuple(i for i in range(self.code.n_bdy) if i not in keep)
        rho_a = self.code.boundary_erasure_channel(rho_bulk, keep)
        omega_a = self.code.boundary_erasure_channel(self.sigma, keep)
        rec = (
            self.petz_recover(rho_a, keep)
            if method == "petz"
            else self.twirled_petz_recover(rho_a, keep)
        )
        fid = uhlmann_fidelity(rho_bulk, rec)
        td = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(_herm(rho_bulk - rec)))))
        delta_d = max(
            0.0,
            quantum_relative_entropy(rho_bulk, self.sigma)
            - quantum_relative_entropy(rho_a, omega_a),
        )
        return WedgeRecoveryReport(
            region_A=keep,
            erased_A_bar=erased,
            rho_bulk_recovered=rec,
            uhlmann_fidelity=fid,
            trace_distance=td,
            relative_entropy_drop=delta_d,
            jrsww_lower_bound=float(np.exp(-delta_d)),
            method=method,
        )


class QuantumExtremalSurfaceAnalyzer:
    """Computes exact S(rho_A) and discrete QES min-cut S_QES(A) for holographic codes."""

    def __init__(self, code: HolographicIsometryCode) -> None:
        self.code = code

    def analyze_region(self, rho_bulk: ArrayC, region_A: Sequence[int]) -> QESAnalysisResult:
        keep = tuple(sorted(int(i) for i in region_A))
        rho_a = self.code.boundary_erasure_channel(rho_bulk, keep)
        s_exact = von_neumann_entropy(rho_a)
        s_bulk = von_neumann_entropy(rho_bulk)
        n = self.code.n_bdy
        keep_set = set(keep)
        children: dict[int, list[tuple[int, float]]] = {}
        max_node = 0
        for u, v, d_edge in self.code._edges:
            children.setdefault(u, []).append((v, float(np.log(d_edge))))
            if u > max_node:
                max_node = u
            if v > max_node:
                max_node = v
        leaf_start = max_node - n + 1

        def _tree_dp(
            node: int,
        ) -> tuple[
            tuple[float, tuple[tuple[int, int], ...], tuple[int, ...]],
            tuple[float, tuple[tuple[int, int], ...], tuple[int, ...]],
        ]:
            kids = children.get(node)
            if not kids:
                bdy_idx = node - leaf_start
                if bdy_idx in keep_set:
                    return (float("inf"), (), ()), (0.0, (), ())
                return (0.0, (), ()), (float("inf"), (), ())

            child_dps = [(c, w, _tree_dp(c)) for c, w in kids]
            results: list[tuple[float, tuple[tuple[int, int], ...], tuple[int, ...]]] = []
            for state in (0, 1):
                area = 0.0
                cuts: list[tuple[int, int]] = []
                wedges: list[int] = [node] if state == 1 else []
                for c, w, (dp0, dp1) in child_dps:
                    same = dp0 if state == 0 else dp1
                    diff = dp1 if state == 0 else dp0
                    cost_same = same[0]
                    cost_diff = diff[0] + w
                    if cost_same <= cost_diff:
                        area += cost_same
                        cuts.extend(same[1])
                        wedges.extend(same[2])
                    else:
                        area += cost_diff
                        cuts.append((node, c))
                        cuts.extend(diff[1])
                        wedges.extend(diff[2])
                results.append((area, tuple(cuts), tuple(wedges)))
            return results[0], results[1]

        dp_out, dp_in = _tree_dp(0)
        s_out = dp_out[0]
        s_in = dp_in[0] + s_bulk
        if s_in <= s_out:
            s_qes = s_in
            cut_edges = dp_in[1]
            wedge_nodes = dp_in[2]
        else:
            s_qes = s_out
            cut_edges = dp_out[1]
            wedge_nodes = dp_out[2]
        return QESAnalysisResult(
            region_A=keep,
            exact_von_neumann_entropy=s_exact,
            qes_generalized_entropy=float(s_qes),
            minimal_cut_edges=cut_edges,
            bulk_wedge_nodes=wedge_nodes,
            rt_gap=float(s_qes - s_exact),
        )


class ModularFlowConceptExtractor:
    """Tomita-Takesaki modular flow e^{-i s K_A} and multi-scale concept abstraction."""

    def __init__(self, rho_A: ArrayC, support_tol: float = 1e-12) -> None:
        self.rho_A = _herm(rho_A)
        self.tol = float(support_tol)
        evals, evecs = np.linalg.eigh(self.rho_A)
        self._evals = evals
        self._evecs = evecs
        self._mask = evals > self.tol
        self._kappas = np.where(self._mask, -np.log(np.maximum(evals, self.tol)), 0.0)
        self._K_A = _herm((evecs * self._kappas) @ evecs.conj().T)

    @property
    def modular_hamiltonian(self) -> ArrayC:
        return self._K_A

    def flow_operator(self, op_A: ArrayC, s: float) -> ArrayC:
        """Exact modular flow sigma_s(O_A) = exp(-i s K_A) O_A exp(+i s K_A)."""
        o_eig = self._evecs.conj().T @ op_A @ self._evecs
        omega = self._kappas[:, None] - self._kappas[None, :]
        evolved = np.exp(-1j * float(s) * omega) * o_eig
        return self._evecs @ evolved @ self._evecs.conj().T

    def extract_centralizer_invariant(self, op_A: ArrayC, deg_tol: float = 1e-10) -> ArrayC:
        """Exact time-averaged projection E_inv(O_A) = sum_kappa Pi_kappa O_A Pi_kappa."""
        o_eig = self._evecs.conj().T @ op_A @ self._evecs
        omega = np.abs(self._kappas[:, None] - self._kappas[None, :])
        mask = (omega <= deg_tol) & (self._mask[:, None] & self._mask[None, :])
        return self._evecs @ (o_eig * mask) @ self._evecs.conj().T

    def decompose_multiscale_concepts(
        self,
        op_A: ArrayC,
        freq_cutoffs: tuple[float, float] = (1e-8, 1.0),
    ) -> ModularSpectralDecomposition:
        o_eig = self._evecs.conj().T @ op_A @ self._evecs
        omega = np.abs(self._kappas[:, None] - self._kappas[None, :])
        c_low, c_high = float(freq_cutoffs[0]), float(freq_cutoffs[1])
        m_macro = omega <= c_low
        m_meso = (omega > c_low) & (omega <= c_high)
        m_micro = omega > c_high
        op_macro = self._evecs @ (o_eig * m_macro) @ self._evecs.conj().T
        op_meso = self._evecs @ (o_eig * m_meso) @ self._evecs.conj().T
        op_micro = self._evecs @ (o_eig * m_micro) @ self._evecs.conj().T
        bands = {"macro": op_macro, "meso": op_meso, "micro": op_micro}
        energies = {k: float(np.linalg.norm(v, ord="fro") ** 2) for k, v in bands.items()}
        return ModularSpectralDecomposition(
            modular_hamiltonian=self._K_A,
            eigenvalues_rho=self._evals.copy(),
            modular_energies=self._kappas.copy(),
            invariant_operator=op_macro,
            band_operators=bands,
            band_frobenius_energy=energies,
        )

    def verify_kms_identity(self, op_X: ArrayC, op_Y: ArrayC) -> float:
        """Return |Tr(rho_A sigma_{+i}(X) Y) - Tr(rho_A Y X)| on supp(rho_A)."""
        proj = (self._evecs * self._mask.astype(np.float64)) @ self._evecs.conj().T
        x_s = proj @ op_X @ proj
        y_s = proj @ op_Y @ proj
        # sigma_{+i}(X) = rho_A^{-1} X rho_A on supp(rho_A)
        rho_inv = matrix_power_psd(self.rho_A, -1.0, tol=self.tol)
        sig_i_x = rho_inv @ x_s @ self.rho_A
        lhs = np.trace(self.rho_A @ sig_i_x @ y_s)
        rhs = np.trace(self.rho_A @ y_s @ x_s)
        return float(abs(lhs - rhs))


__all__ = [
    "HolographicCodeConfig",
    "WedgeRecoveryReport",
    "QESAnalysisResult",
    "ModularSpectralDecomposition",
    "HolographicIsometryCode",
    "EntanglementWedgeReconstructor",
    "QuantumExtremalSurfaceAnalyzer",
    "ModularFlowConceptExtractor",
    "partial_trace",
    "von_neumann_entropy",
    "quantum_relative_entropy",
    "uhlmann_fidelity",
    "matrix_power_psd",
]
