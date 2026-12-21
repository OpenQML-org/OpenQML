"""Block encoding and mixed-parity spectral filtering of Hermitian signals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._state_workspace import budget_bytes, require_bytes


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
    effective_unitary: np.ndarray


class QuantumSingularValueHolonomyEngine:
    """Exact Block-Encoding, QSVT Chebyshev, and GQSP Spectral Filtering engine."""

    def __init__(
        self,
        *,
        spectrum: Sequence[float],
        coefficients: Sequence[complex],
        evolution_time: float,
        effective_basis: np.ndarray | None = None,
        max_memory_mb: float | None = None,
    ) -> None:
        self.dim = len(spectrum)
        self.gqsp_degree = len(coefficients) - 1
        if self.dim < 2 or self.gqsp_degree < 0:
            raise ValueError("Supply a spectrum and a nonempty polynomial.")
        n_fft = 1 << max(12, (128 * len(coefficients) - 1).bit_length())
        require_bytes(
            16 * (200 * self.dim**2 + 16 * n_fft), budget_bytes(max_memory_mb), "Spectral filtering"
        )
        if np.iscomplexobj(spectrum) or not np.isfinite(evolution_time):
            raise ValueError("Use real eigenvalues and a finite evolution time.")
        self.spectrum = np.array(spectrum, dtype=np.float64, copy=True)
        if (
            self.spectrum.ndim != 1
            or not np.isfinite(self.spectrum).all()
            or np.any(np.abs(self.spectrum) > 1)
            or not self.spectrum.min() < 0 < self.spectrum.max()
            or np.any(self.spectrum == 0)
        ):
            raise ValueError("The spectrum needs negative and positive nonzero values in [-1,1].")
        self.spectrum.flags.writeable = False
        self.evolution_time = float(evolution_time)
        basis = np.eye(self.dim) if effective_basis is None else np.asarray(effective_basis)
        if basis.ndim != 2 or basis.shape[0] != self.dim or not 1 <= basis.shape[1] <= self.dim:
            raise ValueError("The effective basis must map into the signal space.")
        self.basis = np.array(basis, dtype=np.complex128, copy=True)
        if not np.allclose(
            self.basis.conj().T @ self.basis, np.eye(basis.shape[1]), atol=1e-10, rtol=0
        ):
            raise ValueError("The effective basis must have orthonormal columns.")
        self.basis.flags.writeable = False
        p = np.array(coefficients, dtype=np.complex128, copy=True)
        if p.ndim != 1 or not np.isfinite(p).all() or not np.any(p):
            raise ValueError("Use a finite nonzero filter polynomial.")
        # Bound the variation from each Fourier node to its nearest sample.
        peak = np.max(np.abs(np.fft.fft(p, n_fft)))
        variation = (np.pi / n_fft) * np.dot(np.arange(len(p)), np.abs(p))
        if peak + variation >= 1:
            raise ValueError("The GQSP polynomial needs margin below one on the unit circle.")
        q = self._fejer_riesz_complementary(p, n_fft)
        p.flags.writeable = False
        self.coefficients = p
        self._angles = self._gqsp_angles_from_pq(p, q)

    def build_semantic_hermitian(self, stimulus: Sequence[float]) -> np.ndarray:
        """Rotate the supplied spectrum with a signal-dependent unitary."""
        vec = np.asarray(stimulus, dtype=np.float64).ravel()
        if not vec.size or not np.isfinite(vec).all():
            raise ValueError("Supply a nonempty finite signal.")
        padded = np.bincount(np.arange(vec.size) % self.dim, weights=vec, minlength=self.dim)
        idx = np.arange(self.dim, dtype=np.float64)
        outer = np.outer(padded, idx + 1.0)
        k_mat = 0.25 * (outer + outer.T)
        evals_k, evecs_k = np.linalg.eigh(k_mat)
        v_rot = (evecs_k * np.exp(-1j * evals_k)) @ evecs_k.conj().T

        h_mat = (v_rot * self.spectrum) @ v_rot.conj().T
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
    def _fejer_riesz_complementary(p_coeffs: np.ndarray, n_fft: int) -> np.ndarray:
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
        """Apply the supplied polynomial using precomputed signal rotations."""
        d = self.dim
        if h_mat.shape != (d, d) or u_h.shape != (2 * d, 2 * d):
            raise ValueError("The signal and block encoding must match the spectrum.")
        deg = self.gqsp_degree
        p_coeffs = self.coefficients
        thetas, phis, lam = self._angles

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
        if p_succ <= 1e-15:
            raise ValueError("The signal filter has zero success probability.")
        psi_filtered = psi_raw / np.sqrt(p_succ)

        amps_after = evecs.conj().T @ psi_filtered
        low_after = float(np.sum(np.abs(amps_after[low_mask]) ** 2))
        high_after = float(np.sum(np.abs(amps_after[high_mask]) ** 2))

        high_probs = np.abs(amps_after[high_mask]) ** 2
        if high_after <= 1e-15:
            raise ValueError("The high subspace has zero success probability.")
        high_probs = high_probs / high_after

        projected = self.basis.conj().T @ h_mat @ self.basis
        vals, vecs = np.linalg.eigh(projected)
        unitary = (vecs * np.exp(-1j * self.evolution_time * vals)) @ vecs.conj().T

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
            effective_unitary=unitary,
        )
