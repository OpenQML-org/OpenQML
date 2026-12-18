"""HQ-QID v11.0 Genesis — Non-Hermitian Skin-Effect Directional Inference & EP3 Eureka Detector.

Implements:
- Asymmetric Hatano-Nelson non-reciprocal inference chain with exact imaginary-gauge similarity
  transform, disorder-invariant exponential directional gain |G_{N-1,0}| / |G_{0,N-1}| =
  (J_R/J_L)^(N-1),
  point-gap winding number, skin localization ratio (SLR), and SVD stability certificate.
- Exact 3rd-order Exceptional Point (EP3) Jordan-block and PT-symmetric tripartite cavity sensors
  exhibiting cube-root eigenvalue splitting |Delta lambda| ~ eps^(1/3) vs Hermitian linear ~ eps.
- Biorthogonal quantum mechanics & Petermann factor diagnostics (K_n ~ eps^(-4/3) at EP3) with
  noise-adjusted SNR guard.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True, slots=True)
class NHSEDiagnostics:
    """Spectral, topological, and directional amplification diagnostics for Hatano-Nelson chain."""

    eigenvalues: np.ndarray
    skin_localization_ratios: np.ndarray
    mean_slr: float
    directional_gain_ratio: float
    theoretical_gain_ratio: float
    min_singular_value: float
    winding_number: int
    petermann_factors: np.ndarray


@dataclass(frozen=True, slots=True)
class EP3DetectionResult:
    """Output of the 3rd-order Exceptional Point contradiction/Eureka anomaly sensor."""

    anomaly_amplitude: float
    eigenvalues: np.ndarray
    splitting: float
    hermitian_baseline_splitting: float
    amplification_over_hermitian: float
    branch_phase_rad: float
    classification: Literal["CONSISTENT", "EUREKA_SHIFT", "CONTRADICTION", "COLLAPSE_RISK"]
    petermann_max: float
    phase_rigidity_min: float
    noise_adjusted_snr: float


@dataclass(frozen=True, slots=True)
class ScalingVerificationReport:
    """Log-log scaling verification of EP3 cube-root splitting and Petermann divergence."""

    epsilons: np.ndarray
    splittings: np.ndarray
    petermann_max_values: np.ndarray
    splitting_loglog_slope: float
    petermann_loglog_slope: float
    r_squared_splitting: float


def compute_biorthogonal_diagnostics(
    hamiltonian: np.ndarray,
    atol_degeneracy: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (eigenvalues, R_unit, L_biorth, petermann_K, phase_rigidity_r)."""
    h = np.asarray(hamiltonian, dtype=np.complex128)
    evals, r_vecs = np.linalg.eig(h)
    # Unit-normalize right eigenvectors
    r_norms = np.maximum(np.linalg.norm(r_vecs, axis=0), 1e-15)
    r_unit = r_vecs / r_norms[None, :]

    # Compute left eigenvectors via inverse of R (exact when diagonalizable)
    cond = np.linalg.cond(r_unit)
    if np.isfinite(cond) and cond < 1.0 / max(atol_degeneracy, 1e-15):
        l_biorth = np.linalg.inv(r_unit).conj().T  # satisfies L_biorth^dag @ R_unit = I
        l_norms = np.linalg.norm(l_biorth, axis=0)
        petermann = np.maximum(1.0, l_norms**2)
        rigidity = 1.0 / np.sqrt(petermann)
    else:
        n = h.shape[0]
        l_biorth = np.full((n, n), np.nan, dtype=np.complex128)
        petermann = np.full(n, np.inf, dtype=np.float64)
        rigidity = np.zeros(n, dtype=np.float64)
    return evals, r_unit, l_biorth, petermann, rigidity


class HatanoNelsonInferenceChain:
    """Non-reciprocal Hatano-Nelson directional inference chain with topological skin
    accumulation.
    """

    def __init__(
        self,
        num_steps: int,
        hopping_t: float = 1.0,
        asymmetry_g: float = 0.4,
        damping_gamma: float = 0.5,
        disorder_potential: np.ndarray | None = None,
        boundary_feedback: float = 0.0,
    ) -> None:
        self.num_steps = int(num_steps)
        self.hopping_t = float(hopping_t)
        self.asymmetry_g = float(asymmetry_g)
        self.damping_gamma = float(damping_gamma)
        self.j_r = self.hopping_t * float(np.exp(self.asymmetry_g))
        self.j_l = self.hopping_t * float(np.exp(-self.asymmetry_g))
        if disorder_potential is None:
            self.disorder = np.zeros(self.num_steps, dtype=np.float64)
        else:
            arr_d = np.asarray(disorder_potential, dtype=np.float64).ravel()
            if arr_d.size < self.num_steps:
                raise ValueError(
                    f"disorder_potential must have length >= num_steps "
                    f"({self.num_steps}), got {arr_d.size}."
                )
            self.disorder = arr_d[: self.num_steps]
        self.boundary_feedback = float(boundary_feedback)

    def build_hamiltonian(self) -> np.ndarray:
        n = self.num_steps
        h = np.diag(self.disorder - 1j * self.damping_gamma).astype(np.complex128)
        for j in range(n - 1):
            h[j + 1, j] = self.j_r
            h[j, j + 1] = self.j_l
        if abs(self.boundary_feedback) > 0.0:
            h[0, n - 1] += self.boundary_feedback
        return h

    def similarity_transform(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact imaginary-gauge similarity matrices (S, S^{-1}) symmetrizing clean OBC H_HN."""
        r = float(np.exp(self.asymmetry_g))
        powers = r ** np.arange(self.num_steps, dtype=np.float64)
        return np.diag(powers).astype(np.complex128), np.diag(1.0 / powers).astype(np.complex128)

    def greens_function(self, omega: complex = 0.0) -> np.ndarray:
        h = self.build_hamiltonian()
        mat = complex(omega) * np.eye(self.num_steps, dtype=np.complex128) - h
        try:
            return np.linalg.inv(mat)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(mat)

    def propagate_inference(
        self, premise_vector: np.ndarray, omega: complex = 0.0
    ) -> tuple[np.ndarray, float]:
        """Funnel premise state through resolvent G(omega) to boundary conclusion skin mode."""
        v = np.asarray(premise_vector, dtype=np.complex128).ravel()
        out = self.greens_function(omega) @ v
        nrm = max(float(np.linalg.norm(out)), 1e-15)
        out_norm = out / nrm
        return out_norm, float(abs(out_norm[-1]))

    def skin_localization_ratio(
        self, state: np.ndarray, boundary_sites: int | None = None
    ) -> float:
        m = max(1, self.num_steps // 4) if boundary_sites is None else int(boundary_sites)
        p = np.abs(np.asarray(state, dtype=np.complex128).ravel()) ** 2
        return float(np.sum(p[-m:]) / max(float(np.sum(p)), 1e-15))

    def pbc_winding_number(self, base_energy: complex = 0.0, num_k: int = 2048) -> int:
        if abs(self.asymmetry_g) < 1e-12:
            return 0
        k = np.linspace(0.0, 2.0 * np.pi, int(num_k), endpoint=False)
        e_k = (self.j_r + self.j_l) * np.cos(k) + 1j * (self.j_l - self.j_r) * np.sin(k)
        shifted = e_k - complex(base_energy)
        if np.min(np.abs(shifted)) < 1e-12:
            return 0
        phases = np.unwrap(np.angle(shifted))
        # Winding around closed loop (flip sign so J_R > J_L gives +1)
        dphi = float(phases[-1] - phases[0] + np.angle(shifted[0] / shifted[-1]))
        return int(round(-dphi / (2.0 * np.pi)))

    def diagnose(self, omega: complex = 0.0) -> NHSEDiagnostics:
        h = self.build_hamiltonian()
        evals, r_unit, _, petermann, _ = compute_biorthogonal_diagnostics(h)
        slrs = np.array([self.skin_localization_ratio(r_unit[:, i]) for i in range(self.num_steps)])
        g_mat = self.greens_function(omega)
        gain = float(abs(g_mat[-1, 0]) / max(abs(g_mat[0, -1]), 1e-300))
        theo_gain = float((self.j_r / self.j_l) ** (self.num_steps - 1))
        svals = np.linalg.svd(
            complex(omega) * np.eye(self.num_steps, dtype=np.complex128) - h, compute_uv=False
        )
        wind = self.pbc_winding_number(base_energy=complex(omega) + 1j * self.damping_gamma)
        return NHSEDiagnostics(
            eigenvalues=evals,
            skin_localization_ratios=slrs,
            mean_slr=float(np.mean(slrs)),
            directional_gain_ratio=gain,
            theoretical_gain_ratio=theo_gain,
            min_singular_value=float(svals[-1]),
            winding_number=wind,
            petermann_factors=petermann,
        )


class EP3AnomalySensor:
    """Exact 3rd-order Exceptional Point (EP3) cube-root contradiction / Eureka sensor."""

    def __init__(
        self,
        mode: Literal["jordan", "pt_cavity"] = "jordan",
        coupling: float = 1.0,
        base_energy: complex = 0.0,
        detection_threshold: float = 1e-3,
        max_petermann_guard: float = 1e10,
    ) -> None:
        self.mode = mode
        self.coupling = float(coupling)
        self.base_energy = complex(base_energy)
        self.detection_threshold = float(detection_threshold)
        self.max_petermann_guard = float(max_petermann_guard)

    def build_hamiltonian(self, epsilon: float) -> np.ndarray:
        eps = float(epsilon)
        lam0 = self.base_energy
        k = self.coupling
        if self.mode == "jordan":
            return np.array(
                [
                    [lam0, k, 0.0],
                    [0.0, lam0, k],
                    [eps, 0.0, lam0],
                ],
                dtype=np.complex128,
            )
        gamma = np.sqrt(2.0) * k
        return np.array(
            [
                [lam0 + 1j * gamma + eps, k, 0.0],
                [k, lam0, k],
                [0.0, k, lam0 - 1j * gamma],
            ],
            dtype=np.complex128,
        )

    def detect(self, epsilon: float) -> EP3DetectionResult:
        h = self.build_hamiltonian(epsilon)
        evals, _, _, petermann, rigidity = compute_biorthogonal_diagnostics(h)
        diffs = np.abs(evals[:, None] - evals[None, :])
        splitting = float(np.max(diffs))
        base_split = abs(float(epsilon))
        amp = splitting / max(base_split, 1e-15)
        shifted = evals - self.base_energy
        # Principal branch angle (smallest nonnegative angle)
        angles = np.mod(np.angle(shifted), 2.0 * np.pi)
        branch_angle = float(np.min(angles)) if splitting > 1e-14 else 0.0
        k_max = float(np.max(petermann))
        r_min = float(np.min(rigidity))
        snr = float(splitting / np.sqrt(k_max)) if np.isfinite(k_max) and k_max > 0 else 0.0

        if not np.isfinite(k_max) or k_max > self.max_petermann_guard:
            cls: Literal["CONSISTENT", "EUREKA_SHIFT", "CONTRADICTION", "COLLAPSE_RISK"] = (
                "COLLAPSE_RISK"
            )
        elif splitting < self.detection_threshold:
            cls = "CONSISTENT"
        elif epsilon >= 0.0:
            cls = "EUREKA_SHIFT"
        else:
            cls = "CONTRADICTION"

        return EP3DetectionResult(
            anomaly_amplitude=float(epsilon),
            eigenvalues=evals,
            splitting=splitting,
            hermitian_baseline_splitting=base_split,
            amplification_over_hermitian=amp,
            branch_phase_rad=branch_angle,
            classification=cls,
            petermann_max=k_max,
            phase_rigidity_min=r_min,
            noise_adjusted_snr=snr,
        )

    def verify_cube_root_scaling(
        self,
        epsilons: Sequence[float] = tuple(np.logspace(-10, -4, 13)),
    ) -> ScalingVerificationReport:
        eps_arr = np.asarray(epsilons, dtype=np.float64)
        splits = np.empty_like(eps_arr)
        k_vals = np.empty_like(eps_arr)
        for i, e in enumerate(eps_arr):
            res = self.detect(float(e))
            splits[i] = res.splitting
            k_vals[i] = res.petermann_max
        lx = np.log10(np.abs(eps_arr))
        ly = np.log10(np.maximum(splits, 1e-30))
        slope_s, intercept_s = np.polyfit(lx, ly, 1)
        y_pred = slope_s * lx + intercept_s
        ss_res = float(np.sum((ly - y_pred) ** 2))
        ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

        fin = np.isfinite(k_vals) & (k_vals > 0)
        slope_k = (
            float(np.polyfit(lx[fin], np.log10(k_vals[fin]), 1)[0])
            if np.sum(fin) >= 2
            else float("nan")
        )
        return ScalingVerificationReport(
            epsilons=eps_arr,
            splittings=splits,
            petermann_max_values=k_vals,
            splitting_loglog_slope=float(slope_s),
            petermann_loglog_slope=slope_k,
            r_squared_splitting=float(r2),
        )


class NonHermitianReasoningEngine:
    """End-to-end HQ-QID v11.0 Genesis pipeline coupling NHSE funnel -> EP3 detector."""

    def __init__(
        self,
        chain: HatanoNelsonInferenceChain,
        sensor: EP3AnomalySensor,
    ) -> None:
        self.chain = chain
        self.sensor = sensor

    def infer_and_audit(
        self,
        premise_vector: np.ndarray,
        axiom_reference_vector: np.ndarray,
        omega: complex = 0.0,
    ) -> tuple[np.ndarray, NHSEDiagnostics, EP3DetectionResult]:
        out_state, _ = self.chain.propagate_inference(premise_vector, omega=omega)
        diag = self.chain.diagnose(omega=omega)
        ref = np.asarray(axiom_reference_vector, dtype=np.complex128).ravel()
        ref = ref / max(float(np.linalg.norm(ref)), 1e-15)
        # Signed anomaly amplitude from real inner-product discrepancy at the conclusion boundary
        fidelity = float(abs(np.vdot(ref, out_state)))
        eps = float(np.clip(1.0 - fidelity, 0.0, 1.0))
        ep_res = self.sensor.detect(eps)
        return out_state, diag, ep_res


__all__ = [
    "NHSEDiagnostics",
    "EP3DetectionResult",
    "ScalingVerificationReport",
    "compute_biorthogonal_diagnostics",
    "HatanoNelsonInferenceChain",
    "EP3AnomalySensor",
    "NonHermitianReasoningEngine",
]
