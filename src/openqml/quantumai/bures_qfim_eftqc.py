"""Mixed-State SLD-QFIM / Bures-Helstrom Natural Gradient, su(d) Lie-Algebraic Unitary Flow &
Early-FTQC Compiler.

Implements:
- Exact mixed-state Symmetric Logarithmic Derivative QFIM F_jk = Re Tr[rho L_j L_k],
  mean Uhlmann curvature U_jk = Im Tr[rho L_j L_k], and scale-invariant damped
  Bures-Helstrom natural gradient (arXiv:2610.24686; arXiv:2608.29350; arXiv:2608.28379).
- Low-rank su(d) Lie-Algebra Unitary Adapter U' = U_0 exp(K) (arXiv:2509.06100;
  arXiv:2612.10917) preserving exact unitarity with zero-init and O(2dr) parameters.
- Early-FTQC Pauli-frame symplectic tracker + Native-Rz(theta) Repeat-Until-Success (RUS)
  magic budget with a caller-supplied hardware profile.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import expm

from ._density_metrics import _sld_components

if TYPE_CHECKING:
    from .momentum_qfi import MomentumQFIResult


@dataclass(frozen=True, slots=True)
class SLDCompatibilityCosts:
    """Equal-weight local estimation costs, in the supplied parameter coordinates.

    The measurement term is a trace-norm upper-bound gap, not the attained
    Holevo cost. A deficient QFIM cannot identify every parameter.
    """

    rank: int
    parameter_count: int
    independent_bound: float
    joint_sld_bound: float
    statistical_penalty: float | None
    measurement_upper_penalty: float | None
    fundamental_bound: float | None
    probe_penalty: float | None

    @property
    def joint_upper_bound(self) -> float:
        if self.measurement_upper_penalty is None:
            return float("inf")
        return self.joint_sld_bound + self.measurement_upper_penalty


@dataclass(frozen=True, slots=True)
class SLDGeometryResult:
    """Mixed-state quantum geometric tensor decomposition."""

    qfim: np.ndarray  # (m, m) real symmetric SLD-QFIM = 4 * Bures-Helstrom metric
    uhlmann_curvature: np.ndarray  # (m, m) real antisymmetric mean Uhlmann curvature
    bures_metric: np.ndarray  # (m, m) = 0.25 * qfim

    def local_momentum_spectrum(
        self,
        *,
        spectral_width: float,
        modes: Sequence[int] | None = None,
        max_memory_mb: float | None = None,
    ) -> MomentumQFIResult:
        """Resolve local unitary-generator SLD information in the Fourier basis.

        Only valid when each coordinate generates a Hermitian unitary
        rotation on a distinct ordered site, not for a generic parameter QFIM.
        """
        from .momentum_qfi import momentum_qfi_from_local_qfim

        return momentum_qfi_from_local_qfim(
            self.qfim, spectral_width=spectral_width, modes=modes, max_memory_mb=max_memory_mb
        )

    def compatibility_costs(
        self, *, spectral_gaps=None, rtol: float | None = None
    ) -> SLDCompatibilityCosts:
        """Separate probe, statistical and measurement incompatibility.

        For a unitary pure-probe model the optional generator spectral gaps
        specify the independent single-parameter fundamental bound. Statistical
        and measurement diagnostics also apply to mixed-state SLD geometry.
        See arXiv:2612.46821. No pseudoinverse is used as a finite joint bound
        for an unidentifiable model. Costs depend on parameter units.
        """
        f = np.asarray(self.qfim, dtype=np.float64)
        u = np.asarray(self.uhlmann_curvature, dtype=np.float64)
        if (
            f.ndim != 2
            or f.shape[0] != f.shape[1]
            or u.shape != f.shape
            or not np.all(np.isfinite(f))
            or not np.all(np.isfinite(u))
        ):
            raise ValueError("QFIM and curvature must be finite square matrices of equal size.")
        m = f.shape[0]
        tol = np.finfo(np.float64).eps * max(1, m) if rtol is None else float(rtol)
        if not np.isfinite(tol) or not 0 <= tol < 1:
            raise ValueError("rtol must be finite and in [0, 1).")
        scale = float(np.max(np.abs(f), initial=0.0))
        if not np.allclose(f, f.T, rtol=tol, atol=tol * scale):
            raise ValueError("QFIM must be symmetric.")
        if not np.allclose(u, -u.T, rtol=tol, atol=tol * scale):
            raise ValueError("Uhlmann curvature must be antisymmetric.")
        norm_f = (0.5 * f + 0.5 * f.T) / (scale or 1.0)
        vals, vectors = np.linalg.eigh(norm_f)
        largest = float(np.max(vals, initial=0.0))
        threshold = tol * largest
        if np.any(vals < -threshold):
            raise ValueError("QFIM must be positive semidefinite.")
        rank = int(np.count_nonzero(vals > threshold))
        diagonal = np.diag(f)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            independent = float(np.sum(1.0 / diagonal)) if np.all(diagonal > 0) else float("inf")
            fundamental = probe = None
            if spectral_gaps is not None:
                gaps = np.asarray(spectral_gaps, dtype=np.float64)
                if gaps.shape != (m,) or not np.all(np.isfinite(gaps) & (gaps > 0)):
                    raise ValueError(
                        "Provide one finite positive generator spectral gap per parameter."
                    )
                if np.any(np.sqrt(np.maximum(diagonal, 0.0)) / gaps > 1.0 + tol):
                    raise ValueError("QFIM diagonal exceeds the supplied generator spectral gaps.")
                inverse_gaps = 1.0 / gaps
                fundamental = float(inverse_gaps @ inverse_gaps)
                if np.isfinite(independent) and np.isfinite(fundamental):
                    probe = max(0.0, independent - fundamental)
                elif np.isfinite(fundamental):
                    probe = float("inf")
            if rank != m:
                statistical = float("inf") if np.isfinite(independent) else None
                return SLDCompatibilityCosts(
                    rank, m, independent, float("inf"), statistical, None, fundamental, probe
                )
            if m == 0:
                return SLDCompatibilityCosts(0, 0, 0.0, 0.0, 0.0, 0.0, fundamental, probe)
            inv_vals = (1.0 / vals) / scale
            joint = float(np.sum(inv_vals))
            if not np.isfinite(joint):
                raise ValueError("Joint SLD bound exceeds representable precision.")
            statistical = max(0.0, joint - independent)
            # Transform into the eigenbasis before applying inverse factors.
            weighted = vectors.T @ (0.5 * u - 0.5 * u.T) @ vectors
            weighted = (inv_vals[:, None] * weighted) * inv_vals[None, :]
        if not np.all(np.isfinite(weighted)):
            raise ValueError("Measurement incompatibility exceeds representable precision.")
        measurement = float(np.sum(np.linalg.svd(weighted, compute_uv=False)))
        return SLDCompatibilityCosts(
            rank, m, independent, joint, statistical, measurement, fundamental, probe
        )


@dataclass(frozen=True, slots=True)
class EarlyFTQCProfile:
    """Caller-supplied physical and logical resource assumptions."""

    name: str
    code_family: str
    distance: int
    physical_per_logical: int
    logical_error_per_cycle: float
    cycle_time_us: float
    all_to_all_shuttling: bool

    def __post_init__(self) -> None:
        if any(
            isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1
            for x in (self.distance, self.physical_per_logical)
        ):
            raise ValueError("distance and physical_per_logical must be positive integers.")
        if (
            not 0 <= self.logical_error_per_cycle <= 1
            or not np.isfinite(self.cycle_time_us)
            or self.cycle_time_us <= 0
        ):
            raise ValueError("Invalid error probability or cycle time.")


@dataclass(frozen=True, slots=True)
class EFTQCResourceEstimate:
    """Early-FTQC logical resource and magic-injection cost summary."""

    profile_name: str
    logical_qubits: int
    physical_qubits: int
    clifford_gates_tracked_free: int
    non_clifford_rz_gates: int
    expected_rus_injections: float
    magic_sparsity_penalty: float
    estimated_logical_error: float


def compute_sld_qfim_and_uhlmann(
    rho: np.ndarray,
    drho: np.ndarray,
    eig_tol: float = 0.0,
) -> SLDGeometryResult:
    """Compute the mixed-state SLD-QFIM and mean Uhlmann curvature.

    Positive eigenvalues are retained by default, regardless of scale.
    Supply a positive eig_tol explicitly to truncate small denominators.
    """
    _, weighted = _sld_components(rho, drho, cutoff=eig_tol)
    qgt = np.einsum("mab,nab->mn", weighted, weighted.conj())
    qfim = 0.5 * (np.real(qgt) + np.real(qgt).T)
    uhlmann = 0.5 * (np.imag(qgt) - np.imag(qgt).T)
    return SLDGeometryResult(qfim=qfim, uhlmann_curvature=uhlmann, bures_metric=0.25 * qfim)


def bures_natural_gradient_step(
    grad: np.ndarray,
    qfim_blocks: list[np.ndarray],
    lr: float,
    eps: float = 1e-4,
) -> np.ndarray:
    """Scale-invariant damped Bures-Helstrom natural gradient update (arXiv:2608.28379)."""
    g_vec = np.asarray(grad, dtype=np.float64).reshape(-1)
    expected_len = sum(int(np.asarray(f_blk).shape[0]) for f_blk in qfim_blocks)
    if g_vec.size != expected_len:
        raise ValueError(
            f"grad length ({g_vec.size}) must match total QFIM block dimension ({expected_len})."
        )
    if not qfim_blocks:
        return np.empty(0, dtype=np.float64)
    updates: list[np.ndarray] = []
    offset = 0
    for f_blk in qfim_blocks:
        ml = f_blk.shape[0]
        g_blk = g_vec[offset : offset + ml]
        offset += ml
        g_metric = 0.25 * np.asarray(f_blk, dtype=np.float64)
        scale = max(float(np.trace(g_metric)) / max(ml, 1), 1e-8)
        g_hat = g_metric / scale
        delta = np.linalg.solve(g_hat + eps * np.eye(ml), g_blk)
        updates.append(-lr * delta)
    return np.concatenate(updates, axis=0)


class LieAlgebraicUnitaryFlow:
    """Low-rank su(d) unitary adapter U' = U0 @ exp(K), rank(K) <= 2r (arXiv:2509.06100).

    Starts identically at U0 (zero-initialized B) and preserves U'^dag U' = I exactly
    with 2*d*r complex parameters instead of d^2.
    """

    def __init__(self, u0: np.ndarray, rank: int, seed: int | None = None) -> None:
        self.u0 = np.asarray(u0, dtype=np.complex128)
        self.dim = self.u0.shape[0]
        self.rank = int(rank)
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(max(self.dim, 1))
        self.a_mat = rng.normal(0.0, scale, size=(self.dim, self.rank)) + 1j * rng.normal(
            0.0, scale, size=(self.dim, self.rank)
        )
        self.b_mat = np.zeros((self.dim, self.rank), dtype=np.complex128)

    def adapted_unitary(self) -> np.ndarray:
        """Compute exact adapted unitary U' = U0 @ exp(K), K in su(d)."""
        k_gen = self.b_mat @ self.a_mat.conj().T - self.a_mat @ self.b_mat.conj().T
        k_gen = k_gen - (np.trace(k_gen) / self.dim) * np.eye(self.dim, dtype=np.complex128)
        return self.u0 @ expm(k_gen)

    @property
    def compression_ratio(self) -> float:
        """Parameter count ratio relative to full d x d unitary matrix."""
        return float(2 * self.dim * self.rank) / float(self.dim * self.dim)


class PauliFrameTracker:
    """2N-bit classical symplectic Pauli-frame tracker (arXiv:2611.13301).

    Tracks Pauli X/Z frames in O(1) per Clifford gate (H, S, CNOT, CZ) so Clifford
    corrections incur zero quantum gate cost on Early-FTQC processors.
    """

    def __init__(self, num_qubits: int) -> None:
        self.num_qubits = int(num_qubits)
        self.x_frame = np.zeros(self.num_qubits, dtype=np.uint8)
        self.z_frame = np.zeros(self.num_qubits, dtype=np.uint8)
        self.tracked_clifford_count = 0

    def inject_pauli(self, qubit: int, x_bit: int = 0, z_bit: int = 0) -> None:
        self.x_frame[qubit] ^= np.uint8(x_bit & 1)
        self.z_frame[qubit] ^= np.uint8(z_bit & 1)

    def apply_h(self, qubit: int) -> None:
        """H conjugates X <-> Z."""
        self.x_frame[qubit], self.z_frame[qubit] = self.z_frame[qubit], self.x_frame[qubit]
        self.tracked_clifford_count += 1

    def apply_s(self, qubit: int) -> None:
        """S conjugates X -> Y (Z ^= X), Z -> Z."""
        self.z_frame[qubit] ^= self.x_frame[qubit]
        self.tracked_clifford_count += 1

    def apply_cnot(self, control: int, target: int) -> None:
        """CNOT propagates X_c -> X_c X_t and Z_t -> Z_c Z_t."""
        self.x_frame[target] ^= self.x_frame[control]
        self.z_frame[control] ^= self.z_frame[target]
        self.tracked_clifford_count += 1

    def apply_cz(self, q0: int, q1: int) -> None:
        """CZ propagates X_0 -> X_0 Z_1 and X_1 -> Z_0 X_1."""
        self.z_frame[q1] ^= self.x_frame[q0]
        self.z_frame[q0] ^= self.x_frame[q1]
        self.tracked_clifford_count += 1


def magic_sparsity_penalty(rz_angles: np.ndarray, gamma: float = 1.0) -> float:
    """Differentiable Early-FTQC non-Clifford penalty: gamma * sum sin^2(2 * theta_i).

    Vanishes identically at Clifford angles {0, pi/2, pi, 3pi/2}.
    """
    angles = np.asarray(rz_angles, dtype=np.float64)
    return float(gamma * np.sum(np.sin(2.0 * angles) ** 2))


def estimate_eftqc_resources(
    logical_qubits: int,
    clifford_gates: int,
    rz_angles: np.ndarray,
    profile: EarlyFTQCProfile,
    clifford_tol: float = 1e-2,
) -> EFTQCResourceEstimate:
    """Estimate Early-FTQC logical resources using native Rz(theta) RUS injection
    (arXiv:2503.20963).
    """
    if not isinstance(profile, EarlyFTQCProfile):
        raise ValueError("Supply an EarlyFTQCProfile.")
    prof = profile
    angles = np.asarray(rz_angles, dtype=np.float64).reshape(-1)
    # Count non-Clifford rotations where sin^2(2*theta) > tol
    non_clifford_mask = np.sin(2.0 * angles) ** 2 > clifford_tol
    non_clifford_count = int(np.sum(non_clifford_mask))
    # Expected Repeat-Until-Success (RUS) injections = 2.0 per non-Clifford Rz(theta)
    expected_rus = 2.0 * non_clifford_count
    depth_cycles = max(1, int(np.ceil(expected_rus / max(logical_qubits, 1))))
    est_err = 1.0 - (1.0 - prof.logical_error_per_cycle) ** (logical_qubits * depth_cycles)
    return EFTQCResourceEstimate(
        profile_name=prof.name,
        logical_qubits=logical_qubits,
        physical_qubits=logical_qubits * prof.physical_per_logical,
        clifford_gates_tracked_free=clifford_gates,
        non_clifford_rz_gates=non_clifford_count,
        expected_rus_injections=expected_rus,
        magic_sparsity_penalty=magic_sparsity_penalty(angles),
        estimated_logical_error=float(est_err),
    )
