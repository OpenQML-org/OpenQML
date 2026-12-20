"""Quantum Many-Body Scars, Discrete Time Crystals & Group/Gauge-Equivariant QNNs (v6.0).

Implements 2025-2026 non-thermalizing quantum memory & symmetry-protected QNN primitives:
1. PXP Quantum Many-Body Scar (QMBS) Non-Thermalizing Memory with persistent Z2 Neel
   fidelity revivals and subsystem non-Markovian trace-distance backflow
   (Faugno et al., Sep 2026, arXiv:2609.05699; Banerjee, NJP 2026, arXiv:2507.23757).
2. Floquet Many-Body Localized Discrete Time Crystal Quantum Reservoir (DTC-QRC)
   with pi-paired period-doubled (2T) subharmonic order and closed-form ridge readout
   (Zhang et al., Aug 2025, arXiv:2508.15230; Camacho & Fauseweh, QST 2026, arXiv:2605.27211).
3. Group-Equivariant (SU(2) / S_n) & Z_2 Lattice Gauge-Invariant (Gauss-Law) Twirling
   Projector + Exact Gram-Schmidt Dynamical Lie Algebra (DLA) Dimension Verifier
   (Park & Park, May 2026, arXiv:2602.06381; Azad et al., Jul 2026, arXiv:2507.19203;
    Lan & Huang, Jul 2026, arXiv:2606.31536).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_all(ops: Sequence[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


@dataclass(frozen=True, slots=True)
class PXPScarRevivalResult:
    """Result of PXP quantum many-body scar revival & non-Markovian backflow simulation."""

    times: np.ndarray
    neel_fidelities: np.ndarray
    first_revival_fidelity: float
    first_revival_time: float
    subsystem_backflow: float


@dataclass(frozen=True, slots=True)
class DTCSubharmonicResult:
    """Result of Floquet MBL-DTC period-doubled (2T) subharmonic memory evolution."""

    stroboscopic_z0: np.ndarray
    subharmonic_alternation_score: float
    features: np.ndarray


@dataclass(frozen=True, slots=True)
class GaugeEquivarianceResult:
    """Result of Z2 Gauss-law gauge projection and exact DLA dimension audit."""

    max_gauss_commutator: float
    equivariant_dla_dim: int
    unstructured_hea_dim_upper: int


def build_pxp_hamiltonian(n_qubits: int, pbc: bool = True) -> sparse.csr_matrix:
    """Sparse PXP scar Hamiltonian H = sum_i P_{i-1} X_i P_{i+1}, P = |0><0|."""
    dim = 1 << n_qubits
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for state in range(dim):
        for i in range(n_qubits):
            left = (i - 1) % n_qubits if pbc else i - 1
            right = (i + 1) % n_qubits if pbc else i + 1
            left_zero = True if left < 0 else (((state >> left) & 1) == 0)
            right_zero = True if right >= n_qubits else (((state >> right) & 1) == 0)
            if left_zero and right_zero:
                rows.append(state ^ (1 << i))
                cols.append(state)
                data.append(1.0)

    return sparse.csr_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.complex128)


def _reduced_density_matrix(psi: np.ndarray, n_qubits: int, keep: list[int]) -> np.ndarray:
    trace_out = [q for q in range(n_qubits) if q not in keep]
    tensor = psi.reshape([2] * n_qubits)
    mat = np.transpose(tensor, keep + trace_out).reshape(1 << len(keep), 1 << len(trace_out))
    return mat @ mat.conj().T


class PXPQuantumScarMemory:
    """Non-thermalizing PXP Quantum Many-Body Scar memory simulator."""

    def __init__(self, n_qubits: int = 8, pbc: bool = True) -> None:
        if n_qubits < 4 or n_qubits % 2 != 0:
            raise ValueError("n_qubits must be an even integer >= 4.")
        self.n_qubits = int(n_qubits)
        self.H = build_pxp_hamiltonian(self.n_qubits, pbc=pbc)

    def simulate_neel_revivals(self, t_max: float = 8.0, n_steps: int = 81) -> PXPScarRevivalResult:
        """Evolve |Z2> = |1010...> under H_PXP and measure revival fidelity & backflow."""
        neel_idx = sum(1 << i for i in range(0, self.n_qubits, 2))
        psi0 = np.zeros(1 << self.n_qubits, dtype=np.complex128)
        psi0[neel_idx] = 1.0

        times = np.linspace(0.0, t_max, n_steps)
        dt = float(times[1] - times[0])
        psi = psi0.copy()

        fids = np.empty(n_steps, dtype=np.float64)
        sub_rhos: list[np.ndarray] = []
        for k in range(n_steps):
            fids[k] = float(np.abs(np.vdot(psi0, psi)) ** 2)
            sub_rhos.append(_reduced_density_matrix(psi, self.n_qubits, keep=[0, 2]))
            if k < n_steps - 1:
                psi = expm_multiply(-1j * dt * self.H, psi)

        # Locate first major scar revival peak after initial decay (t > 2.0)
        mask = times > 2.0
        rev_idx = int(np.argmax(fids[mask])) + int(np.flatnonzero(mask)[0])
        rho0 = sub_rhos[0]
        trace_dists = np.array(
            [0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(rho - rho0)))) for rho in sub_rhos],
            dtype=np.float64,
        )
        # Non-Markovian information backflow: integral of max(0, -dD/dt) or dD/dt revivals
        backflow = float(np.sum(np.maximum(0.0, -np.diff(trace_dists))))
        return PXPScarRevivalResult(
            times=times,
            neel_fidelities=fids,
            first_revival_fidelity=float(fids[rev_idx]),
            first_revival_time=float(times[rev_idx]),
            subsystem_backflow=backflow,
        )


class FloquetDTCReservoir:
    """Many-Body Localized Discrete Time Crystal Quantum Reservoir (DTC-QRC).

    Drives stroboscopic Floquet unitary U_F = exp(-i g sum X_i) exp(-i sum phi_i Z_i Z_{i+1} - i
    sum h_i Z_i)
    near the pi-pulse point g ~ pi/2 (producing exact period-2T subharmonic magnetization locking).
    """

    def __init__(
        self,
        n_qubits: int = 6,
        g: float = 0.48 * np.pi,
        phi: np.ndarray | None = None,
        h: np.ndarray | None = None,
    ) -> None:
        self.n_qubits = int(n_qubits)
        self.dim = 1 << self.n_qubits
        self.g = float(g)
        self.phi = (
            np.asarray(phi, dtype=np.float64)
            if phi is not None
            else np.linspace(-1.4 * np.pi, -0.6 * np.pi, self.n_qubits - 1)
        )
        self.h = (
            np.asarray(h, dtype=np.float64)
            if h is not None
            else np.linspace(-0.7 * np.pi, 0.7 * np.pi, self.n_qubits)
        )

        basis = np.arange(self.dim, dtype=np.uint32)
        self.z_signs = np.array(
            [1.0 - 2.0 * ((basis >> (self.n_qubits - 1 - i)) & 1) for i in range(self.n_qubits)],
            dtype=np.float64,
        )
        diag_e = np.sum(
            self.phi[:, None] * (self.z_signs[:-1] * self.z_signs[1:]), axis=0
        ) + np.sum(self.h[:, None] * self.z_signs, axis=0)
        self.phase_diag = np.exp(-1j * diag_e)
        c, s = np.cos(self.g), -1j * np.sin(self.g)
        self.rx_kick = np.array([[c, s], [s, c]], dtype=np.complex128)

    def _apply_kick_all(self, psi: np.ndarray) -> np.ndarray:
        state = psi.reshape([2] * self.n_qubits)
        for q in range(self.n_qubits):
            state = np.tensordot(self.rx_kick, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        return state.reshape(self.dim)

    def encode_input(self, x: np.ndarray) -> np.ndarray:
        state = np.array([1.0 + 0.0j], dtype=np.complex128)
        for angle in np.asarray(x, dtype=np.float64):
            q_st = np.array([np.cos(0.5 * angle), np.sin(0.5 * angle)], dtype=np.complex128)
            state = np.kron(state, q_st)
        return state

    def measure_features(self, psi: np.ndarray) -> np.ndarray:
        probs = np.abs(psi) ** 2
        z1 = self.z_signs @ probs
        z2 = (self.z_signs[:-1] * self.z_signs[1:]) @ probs
        return np.concatenate([z1, z2])

    def evolve_subharmonic(self, x: np.ndarray, n_cycles: int = 12) -> DTCSubharmonicResult:
        """Evolve under U_F for n_cycles and measure period-2T subharmonic order."""
        psi = self.encode_input(x)
        z0_hist = np.empty(n_cycles + 1, dtype=np.float64)
        z0_hist[0] = float(self.z_signs[0] @ (np.abs(psi) ** 2))
        feat_chunks: list[np.ndarray] = []

        for t in range(1, n_cycles + 1):
            psi = self._apply_kick_all(self.phase_diag * psi)
            f_t = self.measure_features(psi)
            z0_hist[t] = float(f_t[0])
            if t % 3 == 0:
                feat_chunks.append(f_t)

        # Period-2T subharmonic order: (-1)^t * <Z_0(t)> stays high
        alt_signs = (-1.0) ** np.arange(n_cycles + 1)
        sub_score = float(np.mean(alt_signs * z0_hist))
        return DTCSubharmonicResult(
            stroboscopic_z0=z0_hist,
            subharmonic_alternation_score=sub_score,
            features=np.concatenate(feat_chunks),
        )


def su2_swap_generator(n_qubits: int, i: int, j: int) -> np.ndarray:
    """SU(2)-equivariant 2-qubit Heisenberg exchange generator X_i X_j + Y_i Y_j + Z_i Z_j."""
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n_qubits, exponent_scale=2, itemsize=16, copies=3, label="SU(2) swap generator"
    )
    total = np.zeros((1 << n_qubits, 1 << n_qubits), dtype=np.complex128)
    for P in (_X2, _Y2, _Z2):
        ops = [_I2] * n_qubits
        ops[i] = P
        ops[j] = P
        total += _kron_all(ops)
    return total


def permutation_matrix(perm: tuple[int, ...]) -> np.ndarray:
    """Qubit-permutation representation Pi(sigma) on (C^2)^{tensor n}."""
    from ..compute.kernel import check_qubit_memory_budget

    n = len(perm)
    check_qubit_memory_budget(
        n, exponent_scale=2, itemsize=16, copies=2, label="Qubit permutation matrix"
    )
    dim = 1 << n
    U = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(dim):
        bits = [(idx >> (n - 1 - q)) & 1 for q in range(n)]
        new_bits = [bits[perm[q]] for q in range(n)]
        new_idx = sum(b << (n - 1 - q) for q, b in enumerate(new_bits))
        U[new_idx, idx] = 1.0
    return U


def twirl_finite_group(op: np.ndarray, group_reps: Sequence[np.ndarray]) -> np.ndarray:
    """Exact group twirling T_G[op] = (1/|G|) sum_{g in G} R(g) op R(g)^dag."""
    acc = np.zeros_like(op, dtype=np.complex128)
    for R in group_reps:
        acc += R @ op @ R.conj().T
    return acc / float(len(group_reps))


def z2_gauss_law_operators(n_sites: int) -> list[np.ndarray]:
    """(1+1)d Z_2 lattice gauge theory Gauss-law generators G_m = X_{m-1,m} Z_m X_{m,m+1}."""
    n_qubits = 2 * n_sites
    g_list: list[np.ndarray] = []
    for m in range(n_sites):
        ops = [_I2] * n_qubits
        ops[2 * m] = _Z2
        ops[(2 * m - 1) % n_qubits] = _X2
        ops[(2 * m + 1) % n_qubits] = _X2
        g_list.append(_kron_all(ops))
    return g_list


def project_gauge_invariant_generator(H: np.ndarray, g_list: Sequence[np.ndarray]) -> np.ndarray:
    """Exact O(L) sequential Z_2^{tensor L} gauge-invariant twirl enforcing [H_proj, G_m] = 0."""
    H_proj = np.asarray(H, dtype=np.complex128).copy()
    for G in g_list:
        H_proj = 0.5 * (H_proj + G @ H_proj @ G)
    return H_proj


def compute_exact_dla_dim(
    generators: Sequence[np.ndarray], tol: float = 1e-9, max_dim: int = 256
) -> int:
    """Compute exact real dimension of Dynamical Lie Algebra g = Lie({i H_k})."""
    basis: list[np.ndarray] = []

    def try_add(M: np.ndarray) -> bool:
        V = M.copy()
        for B in basis:
            V -= float(np.real(np.vdot(B, V))) * B
        nrm = float(np.sqrt(max(0.0, float(np.real(np.vdot(V, V))))))
        if nrm > tol:
            basis.append(V / nrm)
            return True
        return False

    for H in generators:
        try_add(1j * np.asarray(H, dtype=np.complex128))

    start = 0
    while start < len(basis) and len(basis) < max_dim:
        end = len(basis)
        for a in range(start, end):
            for b in range(end):
                try_add(basis[a] @ basis[b] - basis[b] @ basis[a])
                if len(basis) >= max_dim:
                    return len(basis)
        start = end
    return len(basis)


def audit_z2_gauge_equivariance(n_sites: int = 2, seed: int = 7) -> GaugeEquivarianceResult:
    """Project random local generators onto the Z_2 Gauss-law commutant & audit DLA dim."""
    n_qubits = 2 * n_sites
    dim = 1 << n_qubits
    g_list = z2_gauss_law_operators(n_sites)
    rng = np.random.default_rng(seed)

    proj_gens: list[np.ndarray] = []
    max_comm = 0.0
    for _ in range(3):
        A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        H = 0.5 * (A + A.conj().T)
        H_g = project_gauge_invariant_generator(H, g_list)
        proj_gens.append(H_g)
        for G in g_list:
            max_comm = max(max_comm, float(np.linalg.norm(H_g @ G - G @ H_g)))

    dla_dim = compute_exact_dla_dim(proj_gens, max_dim=128)
    return GaugeEquivarianceResult(
        max_gauss_commutator=max_comm,
        equivariant_dla_dim=dla_dim,
        unstructured_hea_dim_upper=(4**n_qubits) - 1,
    )


__all__ = [
    "DTCSubharmonicResult",
    "FloquetDTCReservoir",
    "GaugeEquivarianceResult",
    "PXPQuantumScarMemory",
    "PXPScarRevivalResult",
    "audit_z2_gauge_equivariance",
    "build_pxp_hamiltonian",
    "compute_exact_dla_dim",
    "permutation_matrix",
    "project_gauge_invariant_generator",
    "su2_swap_generator",
    "twirl_finite_group",
    "z2_gauss_law_operators",
]
