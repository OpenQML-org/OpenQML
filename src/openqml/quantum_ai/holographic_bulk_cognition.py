"""Boundary erasure, recovery, minimal cuts and modular flow for isometric codes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ResourceError
from ..ir.core import integer
from ._optical import checked_isometry
from ._state_workspace import budget_bytes, require_bytes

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


def _haar_isometry(d_out: int, d_in: int, rng: np.random.Generator) -> ArrayC:
    z = rng.standard_normal((d_out, d_in)) + 1j * rng.standard_normal((d_out, d_in))
    q, r = np.linalg.qr(z, mode="reduced")
    diag_r = np.diag(r)
    phases = np.where(np.abs(diag_r) > 1e-15, diag_r / np.abs(diag_r), 1.0)
    return q * phases[None, :]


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
    """An isometry from logical sites to boundary sites with a shared local dimension."""

    def __init__(
        self, isometry: ArrayC, *, local_dim: int, max_memory_mb: float | None = None
    ) -> None:
        self.local_dim = d = integer(local_dim, "local_dim", 2)
        self._budget = budget_bytes(max_memory_mb)
        self._V = checked_isometry(isometry, self._budget)
        self._V.flags.writeable = False
        self.d_bdy, self.d_bulk = self._V.shape

        def sites(size):
            n = 0
            while size > 1:
                size, remainder = divmod(size, d)
                if remainder:
                    raise ValueError("Both code dimensions must be powers of local_dim.")
                n += 1
            return n

        self.n_bdy = sites(self.d_bdy)
        self.n_bulk = sites(self.d_bulk)
        self._edges = [(0, j + 1, d) for j in range(self.n_bdy)]

    @classmethod
    def from_tree(
        cls,
        *,
        local_dim: int,
        branching: int,
        depth: int,
        seed: int,
        max_memory_mb: float | None = None,
    ):
        """Compose independent Haar isometries on a regular tree."""
        d = integer(local_dim, "local_dim", 2)
        b = integer(branching, "branching", 2)
        depth = integer(depth, "depth", 1)
        budget = budget_bytes(max_memory_mb)
        count = 1
        for _ in range(depth):
            count *= b
            if count >= budget.bit_length():
                raise ResourceError("The tree isometry exceeds the memory budget.")
        require_bytes(16 * 10 * d ** (count + 1), budget, "Tree isometry")
        rng = np.random.default_rng(seed)
        v = np.eye(d, dtype=np.complex128)
        edges = []
        parents = range(1)
        for _ in range(depth):
            children = range(parents.stop, parents.stop + b * len(parents))
            # Apply each local isometry to a single site without building
            # the Kronecker product of an entire tree level.
            for pos, node in enumerate(parents):
                op = _haar_isometry(d**b, d, rng)
                v = (
                    (v.reshape(d ** (pos * b), d, -1).transpose(0, 2, 1) @ op.T)
                    .transpose(0, 2, 1)
                    .reshape(-1, d)
                )
                edges.extend((node, children[pos * b + j], d) for j in range(b))
            parents = children
        code = cls(v, local_dim=d, max_memory_mb=max_memory_mb)
        code._edges = edges
        return code

    @property
    def isometry(self) -> ArrayC:
        return self._V

    @property
    def code_projector(self) -> ArrayC:
        require_bytes(16 * 5 * self.d_bdy**2, self._budget, "Code projector")
        return _herm(self._V @ self._V.conj().T)

    @property
    def graph_edges(self) -> list[tuple[int, int, int]]:
        return list(self._edges)

    def encode_state(self, rho_bulk: ArrayC) -> ArrayC:
        """Map bulk density matrix rho_bulk -> V rho_bulk V^dagger."""
        require_bytes(16 * 5 * self.d_bdy**2, self._budget, "Full boundary state")
        return _herm(self._V @ rho_bulk @ self._V.conj().T)

    def abstract_to_bulk(self, rho_bdy: ArrayC) -> tuple[ArrayC, float]:
        """Project boundary token state into bulk code subspace."""
        raw = _herm(self._V.conj().T @ rho_bdy @ self._V)
        prob = float(np.real(np.trace(raw)))
        if prob <= 1e-15:
            return np.eye(self.d_bulk, dtype=np.complex128) / float(self.d_bulk), 0.0
        return raw / prob, prob

    def _erasure_blocks(self, region):
        keep = sorted(integer(i, "boundary index") for i in region)
        if len(set(keep)) != len(keep) or any(i >= self.n_bdy for i in keep):
            raise ValueError("Invalid boundary region.")
        other = [i for i in range(self.n_bdy) if i not in keep]
        rows = self.local_dim ** len(keep)
        require_bytes(16 * (6 * self._V.size + 8 * rows**2), self._budget, "Erasure channel")
        # Build the row permutation without needing one array axis per wire.
        order = np.arange(self.d_bdy, dtype=np.intp)
        source = np.zeros_like(order)
        for i in reversed(other + keep):
            source += (order % self.local_dim) * self.local_dim ** (self.n_bdy - 1 - i)
            order //= self.local_dim
        return self._V[source].reshape(-1, rows, self.d_bulk)

    def boundary_erasure_channel(self, rho_bulk: ArrayC, region_A: Sequence[int]) -> ArrayC:
        """Trace discarded legs by contracting the isometry one block at a time."""
        ops = self._erasure_blocks(region_A)
        return _herm(np.einsum("kal,kbl->ab", ops @ rho_bulk, ops.conj()))

    def adjoint_erasure_channel(self, op_A: ArrayC, region_A: Sequence[int]) -> ArrayC:
        """Apply the trace adjoint to a Hermitian observable on the retained region."""
        ops = self._erasure_blocks(region_A)
        return _herm(np.einsum("kal,kam->lm", ops.conj(), op_A @ ops))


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
