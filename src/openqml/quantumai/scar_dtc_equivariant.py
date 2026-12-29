"""Quantum Many-Body Scars, Discrete Time Crystals & Group/Gauge-Equivariant QNNs.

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
from scipy import signal, sparse
from scipy.sparse.linalg import expm_multiply

from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..ir.parameters import real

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
    first_revival_fidelity: float | None
    first_revival_time: float | None
    subsystem_backflow: float


@dataclass(frozen=True, slots=True)
class DTCSubharmonicResult:
    """Result of Floquet MBL-DTC period-doubled (2T) subharmonic memory evolution."""

    stroboscopic_z0: np.ndarray
    subharmonic_alternation_score: float
    features: np.ndarray
    feature_cycles: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class GaugeEquivarianceResult:
    """Result of Z2 Gauss-law gauge projection and exact DLA dimension audit."""

    max_gauss_commutator: float
    equivariant_dla_dim: int
    unstructured_hea_dim_upper: int


def build_pxp_hamiltonian(n_qubits: int, pbc: bool = True) -> sparse.csr_matrix:
    """Sparse PXP scar Hamiltonian H = sum_i P_{i-1} X_i P_{i+1}, P = |0><0|."""
    n_qubits = integer(n_qubits, "n_qubits", 1)
    if type(pbc) is not bool:
        raise ValidationError("pbc must be a boolean.")
    # Python sparse triplets and CSR conversion both require workspace.
    check_qubit_memory_budget(n_qubits, itemsize=128, copies=n_qubits, label="PXP Hamiltonian")
    pbc = pbc and n_qubits > 1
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

    def __init__(self, n_qubits: int, pbc: bool = True) -> None:
        self.n_qubits = integer(n_qubits, "n_qubits", 1)
        self.H = build_pxp_hamiltonian(self.n_qubits, pbc=pbc)
        self.pbc = pbc and self.n_qubits > 1

    def simulate_neel_revivals(
        self,
        t_max: float,
        n_steps: int,
        *,
        subsystem: Sequence[int] | None = None,
        revival_selection: str = "strongest",
    ) -> PXPScarRevivalResult:
        """Report sampled revival peaks and a trace-distance backflow lower bound.

        An odd periodic chain uses an alternating blockade-compatible state with
        both boundary sites unexcited. The backflow witness compares two initial
        states that differ only within the chosen subsystem. No observed peak is
        reported as None; strongest sampled peak preserves the legacy selection.
        """
        t_max = real(t_max)
        n_steps = integer(n_steps, "n_steps", 1)
        if t_max < 0:
            raise ValidationError("t_max must be nonnegative.")
        if revival_selection not in {"first", "strongest"}:
            raise ValidationError("revival_selection must be 'first' or 'strongest'.")
        n = self.n_qubits
        offset = int(self.pbc and n % 2 == 1)
        neel_idx = sum(1 << i for i in range(offset, n, 2))
        excited = [q for q in range(n) if (neel_idx >> (n - 1 - q)) & 1]
        keep = (
            excited[:2] if subsystem is None else [integer(q, "subsystem qubit") for q in subsystem]
        )
        if not keep or len(set(keep)) != len(keep) or any(q >= n for q in keep):
            raise ValidationError("subsystem must contain distinct in-range qubits.")
        # Pick a distinct, blockade-compatible subsystem state with the same environment.
        alt_index = None
        for q in keep:
            shift = n - 1 - q
            if (neel_idx >> shift) & 1:
                alt_index = neel_idx ^ (1 << shift)
                break
            neighbors = ((q - 1) % n, (q + 1) % n) if self.pbc else (q - 1, q + 1)
            if all(not ((neel_idx >> (n - 1 - v)) & 1) for v in neighbors if 0 <= v < n):
                alt_index = neel_idx ^ (1 << shift)
                break
        if alt_index is None:
            raise ValidationError("No distinct blockade-compatible state for this subsystem.")
        budget = check_qubit_memory_budget(n, itemsize=16, copies=12, label="PXP evolution")
        check_qubit_memory_budget(len(keep), exponent_scale=2, copies=6, label="PXP subsystem")
        if n_steps * 32 > budget:
            raise ResourceError("PXP time samples exceed the available memory budget.")
        states = np.zeros((1 << n, 2), dtype=np.complex128)
        states[neel_idx, 0] = states[alt_index, 1] = 1.0

        times = np.linspace(0.0, t_max, n_steps)
        dt = t_max / (n_steps - 1) if n_steps > 1 else 0.0
        fids = np.empty(n_steps, dtype=np.float64)
        distances = np.empty(n_steps, dtype=np.float64)
        propagator = -1j * dt * self.H
        for k in range(n_steps):
            fids[k] = float(np.abs(states[neel_idx, 0]) ** 2)
            delta = _reduced_density_matrix(states[:, 0], n, keep) - _reduced_density_matrix(
                states[:, 1], n, keep
            )
            distances[k] = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(delta))))
            if k + 1 < n_steps and dt != 0.0:
                states = expm_multiply(propagator, states)
        peaks, _ = signal.find_peaks(fids)
        rev_idx = None
        if peaks.size:
            rev_idx = int(
                peaks[0] if revival_selection == "first" else peaks[np.argmax(fids[peaks])]
            )
        backflow = float(np.sum(np.maximum(0.0, np.diff(distances))))
        return PXPScarRevivalResult(
            times=times,
            neel_fidelities=fids,
            first_revival_fidelity=None if rev_idx is None else float(fids[rev_idx]),
            first_revival_time=None if rev_idx is None else float(times[rev_idx]),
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
        n_qubits: int,
        g: float = 0.48 * np.pi,
        phi: np.ndarray | None = None,
        h: np.ndarray | None = None,
    ) -> None:
        self.n_qubits = integer(n_qubits, "n_qubits", 1)
        check_qubit_memory_budget(
            self.n_qubits,
            itemsize=16,
            copies=4 * self.n_qubits + 8,
            label="Floquet reservoir",
        )
        self.dim = 1 << self.n_qubits
        self.g = real(g)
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

        if (
            self.phi.shape != (self.n_qubits - 1,)
            or self.h.shape != (self.n_qubits,)
            or not np.isfinite(self.phi).all()
            or not np.isfinite(self.h).all()
        ):
            raise ValidationError("phi and h must contain one finite value per link and site.")
        basis = np.arange(self.dim, dtype=np.intp)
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
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.n_qubits,) or not np.isfinite(x).all():
            raise ValidationError("Input must contain one finite angle per qubit.")
        state = np.array([1.0 + 0.0j], dtype=np.complex128)
        for angle in x:
            q_st = np.array([np.cos(0.5 * angle), np.sin(0.5 * angle)], dtype=np.complex128)
            state = np.kron(state, q_st)
        return state

    def measure_features(self, psi: np.ndarray) -> np.ndarray:
        probs = np.abs(psi) ** 2
        z1 = self.z_signs @ probs
        z2 = (self.z_signs[:-1] * self.z_signs[1:]) @ probs
        return np.concatenate([z1, z2])

    def evolve_subharmonic(
        self, x: np.ndarray, n_cycles: int, *, feature_stride: int = 3
    ) -> DTCSubharmonicResult:
        """Evolve under U_F for n_cycles and measure period-2T subharmonic order."""
        n_cycles = integer(n_cycles, "n_cycles")
        feature_stride = integer(feature_stride, "feature_stride", 1)
        n_features = 2 * self.n_qubits - 1
        n_samples = max(1, (n_cycles + feature_stride - 1) // feature_stride)
        if 8 * (3 * (n_cycles + 1) + 3 * n_features * n_samples) > resolve_memory_budget_bytes():
            raise ResourceError("Floquet readout exceeds the available memory budget.")
        psi = self.encode_input(x)
        z0_hist = np.empty(n_cycles + 1, dtype=np.float64)
        z0_hist[0] = float(self.z_signs[0] @ (np.abs(psi) ** 2))
        feat_chunks: list[np.ndarray] = []
        feature_cycles: list[int] = []
        if n_cycles == 0:
            feat_chunks.append(self.measure_features(psi))
            feature_cycles.append(0)

        for t in range(1, n_cycles + 1):
            psi = self._apply_kick_all(self.phase_diag * psi)
            f_t = self.measure_features(psi)
            z0_hist[t] = float(f_t[0])
            if t % feature_stride == 0 or t == n_cycles:
                feat_chunks.append(f_t)
                feature_cycles.append(t)

        # Period-2T subharmonic order: (-1)^t * <Z_0(t)> stays high
        alt_signs = (-1.0) ** np.arange(n_cycles + 1)
        sub_score = float(np.mean(alt_signs * z0_hist))
        return DTCSubharmonicResult(
            stroboscopic_z0=z0_hist,
            subharmonic_alternation_score=sub_score,
            features=np.concatenate(feat_chunks),
            feature_cycles=tuple(feature_cycles),
        )


def su2_swap_generator(n_qubits: int, i: int, j: int) -> np.ndarray:
    """SU(2)-equivariant 2-qubit Heisenberg exchange generator X_i X_j + Y_i Y_j + Z_i Z_j."""
    n_qubits = integer(n_qubits, "n_qubits", 2)
    i, j = integer(i, "i"), integer(j, "j")
    if i == j or max(i, j) >= n_qubits:
        raise ValidationError("Exchange sites must be distinct and in range.")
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
    n = len(perm)
    perm = tuple(integer(q, "permutation index") for q in perm)
    if set(perm) != set(range(n)):
        raise ValidationError("perm must be a permutation of all qubit indices.")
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
    if len(group_reps) == 0:
        raise ValidationError("A finite group must contain at least its identity.")
    acc = np.zeros_like(op, dtype=np.complex128)
    for R in group_reps:
        acc += R @ op @ R.conj().T
    return acc / float(len(group_reps))


def z2_gauss_law_operators(n_sites: int) -> list[np.ndarray]:
    """(1+1)d Z_2 lattice gauge theory Gauss-law generators G_m = X_{m-1,m} Z_m X_{m,m+1}."""
    n_sites = integer(n_sites, "n_sites", 1)
    n_qubits = 2 * n_sites
    check_qubit_memory_budget(
        n_qubits, exponent_scale=2, copies=n_sites + 2, label="Gauss-law operators"
    )
    g_list: list[np.ndarray] = []
    for m in range(n_sites):
        ops = [_I2] * n_qubits
        ops[2 * m] = _Z2
        left, right = (2 * m - 1) % n_qubits, (2 * m + 1) % n_qubits
        if left != right:
            ops[left] = ops[right] = _X2
        g_list.append(_kron_all(ops))
    return g_list


def project_gauge_invariant_generator(H: np.ndarray, g_list: Sequence[np.ndarray]) -> np.ndarray:
    """Exact O(L) sequential Z_2^{tensor L} gauge-invariant twirl enforcing [H_proj, G_m] = 0."""
    H_proj = np.asarray(H, dtype=np.complex128).copy()
    for G in g_list:
        H_proj = 0.5 * (H_proj + G @ H_proj @ G)
    return H_proj


def compute_exact_dla_dim(
    generators: Sequence[np.ndarray], tol: float = 1e-9, max_dim: int | None = None
) -> int:
    """Numerical real Lie-algebra rank; fail rather than report a truncated rank."""
    tol = real(tol)
    if tol <= 0:
        raise ValidationError("tol must be positive.")
    if max_dim is not None:
        max_dim = integer(max_dim, "max_dim")
    if len(generators) == 0:
        return 0
    shape = np.shape(generators[0])
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0:
        raise ValidationError("DLA generators must be nonempty square Hermitian matrices.")
    d = shape[0]
    matrix_bytes = 16 * d * d
    memory_dim = resolve_memory_budget_bytes() // matrix_bytes - 5
    if memory_dim < 0:
        raise ResourceError("DLA workspace exceeds available memory.")
    limit = min(d * d, memory_dim, d * d if max_dim is None else max_dim)
    basis: list[np.ndarray] = []

    def try_add(M: np.ndarray) -> bool:
        V = M.copy()
        # Reorthogonalization avoids the loss of rank from accumulated roundoff.
        for _ in range(2):
            for B in basis:
                V -= float(np.real(np.vdot(B, V))) * B
        nrm = float(np.linalg.norm(V))
        if nrm <= tol:
            return False
        if len(basis) >= limit:
            raise ResourceError("DLA dimension exceeds the explicit or available memory budget.")
        basis.append(V / nrm)
        return True

    for H in generators:
        H = np.asarray(H, dtype=np.complex128)
        if H.shape != shape or not np.isfinite(H).all():
            raise ValidationError("DLA generators must be finite and share their shape.")
        scale = float(max(np.max(np.abs(H.real)), np.max(np.abs(H.imag))))
        if scale == 0.0:
            continue
        H = H / scale
        if not np.allclose(H, H.conj().T, rtol=tol, atol=tol):
            raise ValidationError("DLA generators must be Hermitian.")
        try_add(1j * H / np.linalg.norm(H))

    # Closure under the original independent generators implies full Lie closure
    # by bilinearity and the Jacobi identity; no all-pairs expansion is necessary.
    initial = tuple(basis)
    for B in basis:
        for A in initial:
            try_add(A @ B - B @ A)
        if len(basis) == d * d:
            break
    return len(basis)


def audit_z2_gauge_equivariance(
    n_sites: int,
    seed: int | None = None,
    *,
    num_generators: int = 3,
    max_dim: int | None = None,
    tol: float = 1e-9,
) -> GaugeEquivarianceResult:
    """Project random local generators onto the Z_2 Gauss-law commutant & audit DLA dim."""
    n_sites = integer(n_sites, "n_sites", 1)
    num_generators = integer(num_generators, "num_generators", 1)
    n_qubits = 2 * n_sites
    check_qubit_memory_budget(
        n_qubits,
        exponent_scale=2,
        copies=n_sites + num_generators + 6,
        label="Gauge equivariance audit",
    )
    dim = 1 << n_qubits
    g_list = z2_gauss_law_operators(n_sites)
    rng = np.random.default_rng(seed)

    proj_gens: list[np.ndarray] = []
    max_comm = 0.0
    for _ in range(num_generators):
        A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        H = 0.5 * (A + A.conj().T)
        H_g = project_gauge_invariant_generator(H, g_list)
        H_g -= np.trace(H_g) / dim * np.eye(dim)
        proj_gens.append(H_g)
        for G in g_list:
            max_comm = max(max_comm, float(np.linalg.norm(H_g @ G - G @ H_g)))

    dla_dim = compute_exact_dla_dim(proj_gens, tol=tol, max_dim=max_dim)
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
