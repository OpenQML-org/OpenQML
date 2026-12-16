"""HQ-QID v14.0 Pillar 21: Perspective-Neutral Quantum Reference Frame (QRF) Cognition.

Implements exact Z_d 3-system (A, B, C) perspective-neutral Dirac constraint
quantization, Giacomini-Castro-Ruiz-Brukner QRF transformation unitary S_{A->C},
frame-relativity of quantum entanglement (product state S_A(B:C) = 0 transforming
into maximally entangled state S_C(A:B) = log2(d)), exact covariance of relational
Dirac observables D = (x_B - x_C) mod d, and gauge-invariant Born collapse.

Grounded in 2025-2026 frontier research:
- De Vuyst, Hoehn & Tsobanjan, arXiv:2507.14131 (Perspective-neutral, algebraic, and effective QRFs)
- arXiv:2512.19790 (Subsystem entanglement and separability in quantum reference frames)
- arXiv:2603.23601 (Entanglement transference and non-inertial quantum reference frames)
- Ludescher, Mekonnen, Galley & Mueller, arXiv:2607.24976 (QRFs beyond subsystems)
- Chataignier, arXiv:2610.28732 (Interacting quantum reference frames)
- Lo Giudice et al., arXiv:2611.39946 (Regional quantum reference frames for a massless scalar
field)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QRFRelativityResult:
    """Exact verification metrics for Z_d perspective-neutral QRF frame switching."""

    dimension: int
    constraint_err: float
    unitarity_err: float
    perspective_neutral_match_err: float
    entropy_frame_a: float
    entropy_frame_c: float
    log2_dimension: float
    dirac_commutator_err: float
    observable_covariance_err: float
    born_frame_discrepancy: float
    born_pn_discrepancy: float
    post_collapse_covariance_err: float
    post_collapse_constraint_err: float
    post_collapse_entropy_c: float
    born_probs: tuple[float, ...]
    observed_delta: int


class QuantumReferenceFrameEngine:
    """Discrete Z_d 3-system perspective-neutral QRF cognitive observer switcher."""

    def __init__(self, d: int = 6) -> None:
        if d < 2:
            raise ValueError("Cyclic group dimension d must be >= 2.")
        self.d: int = int(d)
        self.U_shift: np.ndarray = np.roll(np.eye(self.d, dtype=np.complex128), 1, axis=0)
        self.U_tot: np.ndarray = np.kron(np.kron(self.U_shift, self.U_shift), self.U_shift)
        self.S_A_to_C: np.ndarray = self._build_qrf_unitary()

    def _build_qrf_unitary(self) -> np.ndarray:
        """Construct exact S_{A->C}: |x_B>|x_C> -> |-x_C mod d>|(x_B - x_C) mod d>."""
        d = self.d
        xb_i, xc_i = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
        cols = (xb_i * d + xc_i).ravel()
        rows = (((-xc_i) % d) * d + ((xb_i - xc_i) % d)).ravel()
        unitary = np.zeros((d * d, d * d), dtype=np.complex128)
        unitary[rows, cols] = 1.0
        return unitary

    @staticmethod
    def entanglement_entropy_bits(psi_bipartite: np.ndarray, dim: int) -> float:
        """Compute exact bipartite von Neumann entanglement entropy in bits."""
        s_vals = np.linalg.svd(psi_bipartite.reshape(dim, dim), compute_uv=False)
        probs = s_vals**2
        probs = probs[probs > 1e-15]
        val = float(-np.sum(probs * np.log2(probs)))
        return 0.0 if abs(val) < 1e-14 else val

    def embed_perspective_neutral(self, psi_bc_a: np.ndarray) -> np.ndarray:
        """Coherent Z_d group averaging embedding |psi_{BC|A}> into H_phys."""
        d = self.d
        g, xb, xc = np.meshgrid(np.arange(d), np.arange(d), np.arange(d), indexing="ij")
        psi_phys = np.zeros((d, d, d), dtype=np.complex128)
        psi_phys[g, (xb + g) % d, (xc + g) % d] = psi_bc_a.reshape(d, d)[xb, xc] / np.sqrt(d)
        return psi_phys

    def switch_frame_and_collapse(
        self,
        x_b0: int = 2,
        seed: int = 42,
    ) -> QRFRelativityResult:
        """Switch observer frame A -> C, proving entanglement relativity & Dirac invariance."""
        d = self.d
        psi_b = np.zeros(d, dtype=np.complex128)
        psi_b[x_b0 % d] = 1.0
        psi_c = np.ones(d, dtype=np.complex128) / np.sqrt(d)
        psi_bc_a = np.kron(psi_b, psi_c)

        s_a_bc = self.entanglement_entropy_bits(psi_bc_a, d)

        psi_phys = self.embed_perspective_neutral(psi_bc_a)
        psi_phys_vec = psi_phys.reshape(-1)
        constraint_err = float(np.linalg.norm(self.U_tot @ psi_phys_vec - psi_phys_vec))

        unitarity_err = float(
            np.linalg.norm(self.S_A_to_C.conj().T @ self.S_A_to_C - np.eye(d * d))
        )
        psi_ab_c = self.S_A_to_C @ psi_bc_a
        psi_ab_pn = (np.sqrt(d) * psi_phys[:, :, 0]).reshape(-1)
        pn_match_err = float(np.linalg.norm(psi_ab_c - psi_ab_pn))

        s_c_ab = self.entanglement_entropy_bits(psi_ab_c, d)
        log2_d = float(np.log2(d))

        # Relational Dirac observable D = (x_B - x_C) mod d
        _, xb_3, xc_3 = np.meshgrid(np.arange(d), np.arange(d), np.arange(d), indexing="ij")
        d_kin_diag = ((xb_3 - xc_3) % d).ravel().astype(np.complex128)
        d_kin = np.diag(d_kin_diag)
        dirac_comm_err = float(np.linalg.norm(self.U_tot @ d_kin - d_kin @ self.U_tot))

        xb_i, xc_i = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
        d_a_diag = ((xb_i - xc_i) % d).ravel().astype(np.complex128)
        d_c_diag = np.tile(np.arange(d), d).astype(np.complex128)
        obs_cov_err = float(
            np.linalg.norm(
                self.S_A_to_C @ np.diag(d_a_diag) @ self.S_A_to_C.conj().T - np.diag(d_c_diag)
            )
        )

        probs_pn = np.array(
            [np.sum(np.abs(psi_phys_vec[d_kin_diag == k]) ** 2) for k in range(d)],
            dtype=np.float64,
        )
        probs_a = np.array(
            [np.sum(np.abs(psi_bc_a[d_a_diag == k]) ** 2) for k in range(d)],
            dtype=np.float64,
        )
        probs_c = np.array(
            [np.sum(np.abs(psi_ab_c[d_c_diag == k]) ** 2) for k in range(d)],
            dtype=np.float64,
        )

        rng = np.random.default_rng(seed)
        k_obs = int(rng.choice(d, p=probs_a / np.sum(probs_a)))

        post_a = np.where(d_a_diag == k_obs, psi_bc_a, 0.0)
        post_a /= np.linalg.norm(post_a)
        post_c = np.where(d_c_diag == k_obs, psi_ab_c, 0.0)
        post_c /= np.linalg.norm(post_c)
        post_pn = np.where(d_kin_diag == k_obs, psi_phys_vec, 0.0)
        post_pn /= np.linalg.norm(post_pn)

        overlap = np.vdot(post_c, self.S_A_to_C @ post_a)
        post_cov_err = float(
            np.linalg.norm(self.S_A_to_C @ post_a - np.exp(1j * np.angle(overlap)) * post_c)
        )
        post_constraint_err = float(np.linalg.norm(self.U_tot @ post_pn - post_pn))
        s_c_post = self.entanglement_entropy_bits(post_c, d)

        return QRFRelativityResult(
            dimension=d,
            constraint_err=constraint_err,
            unitarity_err=unitarity_err,
            perspective_neutral_match_err=pn_match_err,
            entropy_frame_a=s_a_bc,
            entropy_frame_c=s_c_ab,
            log2_dimension=log2_d,
            dirac_commutator_err=dirac_comm_err,
            observable_covariance_err=obs_cov_err,
            born_frame_discrepancy=float(np.max(np.abs(probs_a - probs_c))),
            born_pn_discrepancy=float(np.max(np.abs(probs_pn - probs_a))),
            post_collapse_covariance_err=post_cov_err,
            post_collapse_constraint_err=post_constraint_err,
            post_collapse_entropy_c=s_c_post,
            born_probs=tuple(float(x) for x in probs_a),
            observed_delta=k_obs,
        )


__all__ = ["QRFRelativityResult", "QuantumReferenceFrameEngine"]
