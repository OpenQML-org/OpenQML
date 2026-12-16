"""Pillar 32: GQSP / QSVT Block-Encoding & Mixed-Parity Spectral Threshold Holonomy.

Implements a 100% pure-quantum-native operator-spectrum engine without classical neural
layers or normalization heuristics:
1. Exact Hermitian block-encoding U_H of an 8x8 Hermitian semantic operator H (||H||_op <= 1):
      U_H = [[H, sqrt(I - H^2)], [sqrt(I - H^2), -H]] in U(16).
2. Exact QSVT Chebyshev polynomials T_k(H) for k = 1..4 via alternating projector phase
   shifts Pi_{phi_0} prod_{j=1}^k (U_H Pi_{phi_j}) with canonical phases
   phi_0 = -(k-1)*pi/2, phi_{1..k-1} = pi/2, phi_k = 0.
3. Generalized Quantum Signal Processing (GQSP) mixed-parity spectral threshold filter
   P(H) of degree D = 8 on a 32x32 enlarged unitary via Fejer-Riesz FFT cepstral
   factorization of Q(z) such that |P(e^{i theta})|^2 + |Q(e^{i theta})|^2 = 1.
4. Direct Born-rule post-selection probability p_succ = ||P(H)|psi>||^2 and projective
   decision readout over the filtered eigen-subspace.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GQSPHolonomyReport:
    """Quantitative verification report for Block-Encoding, QSVT, and GQSP filtering."""

    dim: int
    block_encoding_unitarity_err: float
    block_encoding_extraction_err: float
    qsvt_chebyshev_max_err: float
    qsvt_chebyshev_errors: dict[int, float]
    gqsp_unitarity_err: float
    gqsp_spectral_filter_err: float
    high_subspace_weight_before: float
    high_subspace_weight_after: float
    low_subspace_weight_before: float
    low_subspace_weight_after: float
    born_postselection_prob: float
    born_probabilities: tuple[float, ...]
    filtered_state: np.ndarray
    effective_unitary_4d: np.ndarray


class QuantumSingularValueHolonomyEngine:
    """Exact Block-Encoding, QSVT Chebyshev, and GQSP Spectral Filtering engine."""

    def __init__(self, dim: int = 8, gqsp_degree: int = 8) -> None:
        if dim < 4 or dim % 2 != 0:
            raise ValueError("dim must be an even integer >= 4.")
        if gqsp_degree < 2:
            raise ValueError("gqsp_degree must be >= 2.")
        self.dim = int(dim)
        self.gqsp_degree = int(gqsp_degree)

    def build_semantic_hermitian(self, stimulus: Sequence[float]) -> np.ndarray:
        """Construct a well-conditioned Hermitian operator H with ||H||_op <= 0.92.

        Half of the eigenvalues reside in the low-energy subspace [-0.82, -0.38] and
        half in the high-energy signal subspace [+0.38, +0.82], rotated by a
        stimulus-driven unitary generated via exp(-i K_stim).
        """
        vec = np.asarray(stimulus, dtype=np.float64).ravel()
        if vec.size == 0:
            vec = np.ones(self.dim, dtype=np.float64)
        padded = np.resize(vec, self.dim)
        idx = np.arange(self.dim, dtype=np.float64)
        outer = np.outer(padded, idx + 1.0)
        k_mat = 0.25 * (outer + outer.T)
        evals_k, evecs_k = np.linalg.eigh(k_mat)
        v_rot = (evecs_k * np.exp(-1j * evals_k)) @ evecs_k.conj().T

        half = self.dim // 2
        low_eigs = np.linspace(-0.82, -0.38, half)
        high_eigs = np.linspace(0.38, 0.82, self.dim - half)
        eigs = np.concatenate([low_eigs, high_eigs])
        h_mat = (v_rot * eigs) @ v_rot.conj().T
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        return h_mat

    @staticmethod
    def build_block_encoding(h_mat: np.ndarray) -> np.ndarray:
        """Exact unitary block-encoding U_H of Hermitian H with ||H||_op <= 1."""
        evals, evecs = np.linalg.eigh(h_mat)
        evals_clipped = np.clip(evals, -1.0, 1.0)
        comp_eigs = np.sqrt(np.maximum(0.0, 1.0 - evals_clipped**2))
        sqrt_block = (evecs * comp_eigs) @ evecs.conj().T
        top = np.hstack([h_mat, sqrt_block])
        bot = np.hstack([sqrt_block, -h_mat])
        return np.vstack([top, bot])

    @staticmethod
    def _projector_phase(dim: int, phi: float) -> np.ndarray:
        """Reflection phase gate Pi_phi = exp(i phi (2 Pi - I)) on 2*dim space."""
        diag = np.concatenate(
            [
                np.full(dim, np.exp(1j * phi), dtype=np.complex128),
                np.full(dim, np.exp(-1j * phi), dtype=np.complex128),
            ]
        )
        return np.diag(diag)

    def run_qsvt_chebyshev(
        self, h_mat: np.ndarray, u_h: np.ndarray, max_degree: int = 4
    ) -> dict[int, float]:
        """Verify exact QSVT implementation of Chebyshev polynomials T_k(H) for k=1..max_degree."""
        d = h_mat.shape[0]
        evals, evecs = np.linalg.eigh(h_mat)
        errors: dict[int, float] = {}
        for k in range(1, max_degree + 1):
            phi_0 = -(k - 1) * np.pi / 2.0
            u_seq = self._projector_phase(d, phi_0)
            for j in range(1, k + 1):
                phi_j = np.pi / 2.0 if j < k else 0.0
                u_seq = u_seq @ u_h @ self._projector_phase(d, phi_j)
            top_left = u_seq[:d, :d]
            tk_eigs = np.cos(k * np.arccos(np.clip(evals, -1.0, 1.0)))
            tk_exact = (evecs * tk_eigs) @ evecs.conj().T
            errors[k] = float(np.linalg.norm(top_left - tk_exact, ord=2))
        return errors

    @staticmethod
    def _fejer_riesz_complementary(p_coeffs: np.ndarray, n_fft: int = 4096) -> np.ndarray:
        """Compute complementary polynomial Q(z) via FFT cepstral Fejer-Riesz factorization.

        Given P(z) = sum_{k=0}^D p_k z^k with max_{|z|=1} |P(z)| < 1, finds Q(z) of degree D
        satisfying |P(e^{i theta})|^2 + |Q(e^{i theta})|^2 = 1 on the unit circle.
        """
        deg = len(p_coeffs) - 1
        p_pad = np.zeros(n_fft, dtype=np.complex128)
        p_pad[: deg + 1] = p_coeffs
        p_vals = np.fft.fft(p_pad)
        mag_sq = np.real(p_vals * np.conj(p_vals))
        rem = np.maximum(1.0 - mag_sq, 1e-14)
        log_rem = 0.5 * np.log(rem)
        cep = np.fft.ifft(log_rem)
        cep_causal = np.zeros(n_fft, dtype=np.complex128)
        cep_causal[0] = cep[0]
        cep_causal[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
        cep_causal[n_fft // 2] = cep[n_fft // 2]
        q_vals = np.exp(np.fft.fft(cep_causal))
        q_full = np.fft.ifft(q_vals)
        return q_full[: deg + 1]

    @staticmethod
    def _gqsp_angles_from_pq(
        p_coeffs: np.ndarray, q_coeffs: np.ndarray
    ) -> tuple[list[float], list[float], float]:
        """Exact recursive SU(2) decomposition of (P(z), Q(z)) into GQSP angles (theta_j, phi_j,
        lam).
        """
        deg = len(p_coeffs) - 1
        p = np.array(p_coeffs, dtype=np.complex128).copy()
        q = np.array(q_coeffs, dtype=np.complex128).copy()
        thetas: list[float] = []
        phis: list[float] = []

        for j in range(deg, 0, -1):
            a_top = p[j]
            b_top = q[j]
            norm_top = np.hypot(abs(a_top), abs(b_top))
            if norm_top < 1e-15:
                theta_j = 0.0
                phi_j = 0.0
            else:
                theta_j = float(np.arctan2(abs(b_top), abs(a_top)))
                phi_j = float(np.angle(a_top) - np.angle(b_top))
            c = np.cos(theta_j)
            s = np.sin(theta_j)
            ep = np.exp(-1j * phi_j)
            p_new = ep * c * p + s * q
            q_new = ep * s * p - c * q
            p = p_new[1 : j + 1]
            q = q_new[:j]
            thetas.append(theta_j)
            phis.append(phi_j)

        a0, b0 = p[0], q[0]
        theta_0 = float(np.arctan2(abs(b0), abs(a0)))
        lam = float(np.angle(b0)) if abs(b0) > 1e-14 else 0.0
        phi_0 = float(np.angle(a0) - lam) if abs(a0) > 1e-14 else 0.0
        thetas.append(theta_0)
        phis.append(phi_0)

        thetas.reverse()
        phis.reverse()
        return thetas, phis, lam

    def run_gqsp_spectral_filter(
        self, h_mat: np.ndarray, u_h: np.ndarray
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Build a 32x32 GQSP unitary implementing a mixed-parity spectral threshold filter P(H).

        Uses an asymmetric spectral step so both even and odd Chebyshev modes up to degree D=8
        are non-trivial, suppressing low-energy modes [-0.82, -0.38] and preserving high-energy
        signal modes [+0.38, +0.82].
        """
        d = h_mat.shape[0]
        deg = self.gqsp_degree
        grid_n = 256
        thetas_grid = np.linspace(0.0, np.pi, grid_n, endpoint=False) + np.pi / (2.0 * grid_n)
        x_grid = np.cos(thetas_grid)
        # Asymmetric mixed-parity spectral threshold filter (non-zero even & odd harmonics up to
        # D=8)
        target_f = 0.88 / (1.0 + np.exp(-8.5 * (x_grid - 0.06)))

        cheb_coeffs = np.zeros(deg + 1, dtype=np.float64)
        for m in range(deg + 1):
            tm = np.cos(m * thetas_grid)
            weight = 1.0 if m == 0 else 2.0
            cheb_coeffs[m] = weight * float(np.mean(target_f * tm))

        # Ensure strict sub-unitary bound on the unit circle |P(e^{i theta})| <= 0.92
        z_test = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False))
        p_test = np.zeros_like(z_test)
        for k, ck in enumerate(cheb_coeffs):
            p_test += ck * (z_test**k)
        max_abs = float(np.max(np.abs(p_test)))
        if max_abs > 0.92:
            cheb_coeffs = cheb_coeffs * (0.92 / max_abs)

        p_coeffs = cheb_coeffs.astype(np.complex128)
        q_coeffs = self._fejer_riesz_complementary(p_coeffs)
        thetas, phis, lam = self._gqsp_angles_from_pq(p_coeffs, q_coeffs)

        # Exact Szegedy walk unitary W = (2 Pi - I) U_H = [[H, S], [-S, H]] whose k-th power
        # has exact top-left block T_k(H)
        z_refl = np.diag(np.concatenate([np.ones(d), -np.ones(d)]))
        w_walk = z_refl @ u_h
        i_2d = np.eye(2 * d, dtype=np.complex128)

        def rot_gate(theta: float, phi: float, lam_v: float = 0.0) -> np.ndarray:
            c, s = np.cos(theta), np.sin(theta)
            ep = np.exp(1j * phi)
            el = np.exp(1j * lam_v)
            r2 = np.array(
                [[ep * el * c, ep * s], [el * s, -c]],
                dtype=np.complex128,
            )
            return np.kron(r2, i_2d)

        ctrl_w = np.zeros((4 * d, 4 * d), dtype=np.complex128)
        ctrl_w[: 2 * d, : 2 * d] = w_walk
        ctrl_w[2 * d :, 2 * d :] = i_2d

        u_gqsp = rot_gate(thetas[0], phis[0], lam)
        for j in range(1, deg + 1):
            u_gqsp = rot_gate(thetas[j], phis[j], 0.0) @ ctrl_w @ u_gqsp

        unitarity_err = float(np.linalg.norm(u_gqsp.conj().T @ u_gqsp - np.eye(4 * d), ord="fro"))
        p_h_extracted = u_gqsp[:d, :d]
        evals, evecs = np.linalg.eigh(h_mat)
        th_eigs = np.zeros(d, dtype=np.complex128)
        for k, pk in enumerate(p_coeffs):
            th_eigs += pk * np.cos(k * np.arccos(np.clip(evals, -1.0, 1.0)))
        p_h_exact = (evecs * th_eigs) @ evecs.conj().T
        filter_err = float(np.linalg.norm(p_h_extracted - p_h_exact, ord=2))
        return u_gqsp, unitarity_err, filter_err, p_h_extracted

    def evaluate(self, stimulus: Sequence[float]) -> GQSPHolonomyReport:
        """Run full Block-Encoding + QSVT + GQSP spectral threshold filtering and Born readout."""
        h_mat = self.build_semantic_hermitian(stimulus)
        u_h = self.build_block_encoding(h_mat)
        d = self.dim
        be_unit_err = float(np.linalg.norm(u_h.conj().T @ u_h - np.eye(2 * d), ord="fro"))
        be_ext_err = float(np.linalg.norm(u_h[:d, :d] - h_mat, ord="fro"))

        qsvt_errs = self.run_qsvt_chebyshev(h_mat, u_h, max_degree=4)
        qsvt_max_err = max(qsvt_errs.values())

        _, gqsp_unit_err, gqsp_filter_err, p_h = self.run_gqsp_spectral_filter(h_mat, u_h)

        evals, evecs = np.linalg.eigh(h_mat)
        psi_in = np.sum(evecs, axis=1) / np.sqrt(d)
        low_mask = evals < 0.0
        high_mask = ~low_mask

        amps_before = evecs.conj().T @ psi_in
        low_before = float(np.sum(np.abs(amps_before[low_mask]) ** 2))
        high_before = float(np.sum(np.abs(amps_before[high_mask]) ** 2))

        psi_raw = p_h @ psi_in
        p_succ = float(np.real(np.vdot(psi_raw, psi_raw)))
        psi_filtered = psi_raw / np.sqrt(max(p_succ, 1e-15))

        amps_after = evecs.conj().T @ psi_filtered
        low_after = float(np.sum(np.abs(amps_after[low_mask]) ** 2))
        high_after = float(np.sum(np.abs(amps_after[high_mask]) ** 2))

        high_probs = np.abs(amps_after[high_mask]) ** 2
        high_probs = high_probs / max(float(np.sum(high_probs)), 1e-15)

        h_4 = h_mat[:4, :4]
        h_4 = 0.5 * (h_4 + h_4.conj().T)
        e4, v4 = np.linalg.eigh(h_4)
        u_eff_4d = (v4 * np.exp(-1j * 1.15 * e4)) @ v4.conj().T

        return GQSPHolonomyReport(
            dim=d,
            block_encoding_unitarity_err=be_unit_err,
            block_encoding_extraction_err=be_ext_err,
            qsvt_chebyshev_max_err=qsvt_max_err,
            qsvt_chebyshev_errors=qsvt_errs,
            gqsp_unitarity_err=gqsp_unit_err,
            gqsp_spectral_filter_err=gqsp_filter_err,
            high_subspace_weight_before=high_before,
            high_subspace_weight_after=high_after,
            low_subspace_weight_before=low_before,
            low_subspace_weight_after=low_after,
            born_postselection_prob=p_succ,
            born_probabilities=tuple(float(p) for p in high_probs),
            filtered_state=psi_filtered,
            effective_unitary_4d=u_eff_4d,
        )
