"""Kicked-top spectra and Lanczos dynamics for supplied Ising fields and initial states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix

from ..errors import ValidationError
from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes


@dataclass(frozen=True)
class QuantumChaosKrylovResult:
    """Exact verification metrics for Quantum Kicked Top & Lanczos Krylov complexity."""

    spin_j: int
    qkt_unitarity_err_regular: float
    qkt_unitarity_err_chaotic: float
    level_spacing_r_regular: float
    level_spacing_r_chaotic: float
    spectral_transition_delta: float
    krylov_norm_err_integrable: float
    krylov_norm_err_chaotic: float
    krylov_peak_integrable: float
    krylov_peak_chaotic: float
    krylov_final_integrable: float
    krylov_final_chaotic: float
    born_probs: np.ndarray
    collapsed_krylov_index: int


class QuantumChaosKrylovEngine:
    """Quantum Kicked Top Floquet chaos & Lanczos Krylov spread-complexity engine."""

    def __init__(
        self,
        spin_j: int,
        *,
        initial_state,
        times,
        kicks,
        integrable_fields,
        chaotic_fields,
        max_memory_mb=None,
    ) -> None:
        """Each field triple gives the ZZ coupling and the X and Z field strengths."""
        self.J = integer(spin_j, "spin_j", 2)
        self.dim = 2 * self.J + 1
        psi = np.asarray(initial_state, dtype=np.complex128)
        if psi.ndim != 1 or psi.size < 2 or psi.size & (psi.size - 1) or not np.isfinite(psi).all():
            raise ValidationError("Supply a finite state with a power-of-two dimension.")
        norm = np.linalg.norm(psi)
        if not np.isclose(norm, 1, atol=1e-10, rtol=0):
            raise ValidationError("The initial state must have unit norm.")
        self.L = int(psi.size).bit_length() - 1
        self.initial_state = psi / norm
        self.times = np.array(times, dtype=float)
        self.kicks = np.array(kicks, dtype=float)
        self.fields = np.array([integrable_fields, chaotic_fields], dtype=float)
        if (
            self.times.ndim != 1
            or not self.times.size
            or self.kicks.shape != (2,)
            or self.fields.shape != (2, 3)
            or not all(np.isfinite(a).all() for a in (self.times, self.kicks, self.fields))
        ):
            raise ValidationError(
                "Supply a finite time grid, two kick strengths and two field triples."
            )
        require_bytes(
            16
            * (
                12 * self.dim**2
                + 8 * int(psi.size) ** 2
                + 8 * int(psi.size) * (len(self.times) + self.L)
            ),
            budget_bytes(max_memory_mb),
            "Kicked top and Krylov evolution",
        )
        self.m: np.ndarray = np.arange(self.J, -self.J - 1, -1, dtype=np.float64)
        m_col = self.m[1:]
        off = 0.5 * np.sqrt(self.J * (self.J + 1) - m_col * (m_col + 1))
        jx = np.diag(off, k=1) + np.diag(off, k=-1)
        evals_x, v_x = np.linalg.eigh(jx)
        s_phase = (-1j) ** self.m
        v_y = s_phase[:, None] * v_x
        self.U_rot: np.ndarray = (v_y * np.exp(-1j * (np.pi / 2.0) * evals_x)) @ v_y.conj().T

        # Exact even-parity (R_y=+1) basis split into R_z = +/-1 commuting blocks
        cols_ee, cols_eo = [], []
        if self.J % 2 == 0:
            v0 = np.zeros(self.dim, dtype=np.float64)
            v0[self.J] = 1.0
            cols_ee.append(v0)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        for mv in range(1, self.J + 1):
            vec = np.zeros(self.dim, dtype=np.float64)
            vec[self.J - mv] = inv_sqrt2
            vec[self.J + mv] = ((-1.0) ** (self.J - mv)) * inv_sqrt2
            (cols_ee if mv % 2 == 0 else cols_eo).append(vec)
        self.P_ee = np.column_stack(cols_ee)
        self.P_eo = np.column_stack(cols_eo)

    def analyze_kicked_top(self, k_val: float) -> tuple[float, float]:
        """Compute exact unitarity error and even-parity adjacent level-spacing ratio <r>."""
        u_kick = np.exp(-1j * (k_val / (2.0 * self.J)) * (self.m**2))
        u_mat = u_kick[:, None] * self.U_rot
        unitarity_err = float(np.linalg.norm(u_mat.conj().T @ u_mat - np.eye(self.dim)))
        ratios = []
        for proj in (self.P_ee, self.P_eo):
            u_sub = proj.T @ u_mat @ proj
            phases = np.sort(np.angle(np.linalg.eigvals(u_sub)))
            spacings = np.diff(phases)
            spacings = np.append(spacings, (phases[0] + 2.0 * np.pi) - phases[-1])
            s_next = np.roll(spacings, -1)
            ratios.append(np.minimum(spacings, s_next) / np.maximum(spacings, s_next))
        return unitarity_err, float(np.mean(np.concatenate(ratios)))

    def _build_mfi(self, j_zz: float, h_x: float, h_z: float) -> csr_matrix:
        d_spin = 1 << self.L
        states = np.arange(d_spin, dtype=np.int64)
        indices = np.empty((d_spin, self.L + 1), dtype=np.int64)
        values = np.full(indices.shape, h_x, dtype=np.float64)
        diag = np.zeros(d_spin, dtype=np.float64)
        for i in range(self.L):
            zi = 1.0 - 2.0 * ((states >> i) & 1)
            diag += h_z * zi
            if i < self.L - 1:
                zip1 = 1.0 - 2.0 * ((states >> (i + 1)) & 1)
                diag += j_zz * zi * zip1
            indices[:, i + 1] = states ^ (1 << i)
        indices[:, 0] = states
        values[:, 0] = diag
        offsets = np.arange(d_spin + 1) * (self.L + 1)
        return csr_matrix((values.ravel(), indices.ravel(), offsets), shape=(d_spin, d_spin))

    @staticmethod
    def _lanczos_reorth(
        h_mat: csr_matrix, psi0: np.ndarray, tol: float = 1e-12
    ) -> tuple[np.ndarray, np.ndarray]:
        n_dim = h_mat.shape[0]
        q_mat = np.zeros((n_dim, n_dim), dtype=np.complex128)
        a = np.zeros(n_dim, dtype=np.float64)
        b = np.zeros(n_dim, dtype=np.float64)
        q_mat[:, 0] = psi0 / np.linalg.norm(psi0)
        k_dim = 1
        for n in range(n_dim):
            w = h_mat @ q_mat[:, n]
            alpha = float(np.vdot(q_mat[:, n], w).real)
            a[n] = alpha
            w = w - alpha * q_mat[:, n]
            if n > 0:
                w = w - b[n - 1] * q_mat[:, n - 1]
            for _ in range(2):
                w = w - q_mat[:, : n + 1] @ (q_mat[:, : n + 1].conj().T @ w)
            beta = float(np.linalg.norm(w))
            if beta < tol or n == n_dim - 1:
                k_dim = n + 1
                break
            b[n] = beta
            q_mat[:, n + 1] = w / beta
            k_dim = n + 1
        return a[:k_dim], b[: k_dim - 1]

    @staticmethod
    def _krylov_evolve(a: np.ndarray, b: np.ndarray, times: np.ndarray, rng: np.random.Generator):
        k_dim = len(a)
        evals, evecs = eigh_tridiagonal(a, b)
        c0 = evecs[0, :].conj()
        phi_t = evecs @ (np.exp(-1j * np.outer(evals, times)) * c0[:, None])
        probs = np.abs(phi_t) ** 2
        norms = np.sum(probs, axis=0)
        k_t = np.arange(k_dim, dtype=np.float64) @ probs
        p_final = probs[:, -1] / np.sum(probs[:, -1])
        col_n = int(rng.choice(k_dim, p=p_final))
        return k_t, norms, p_final, col_n

    def run_chaos_krylov_audit(self, seed: int | None = None) -> QuantumChaosKrylovResult:
        """Execute QKT regular-vs-chaotic spectral transition & Lanczos Krylov spreading."""
        err_reg, r_reg = self.analyze_kicked_top(self.kicks[0])
        err_cha, r_cha = self.analyze_kicked_top(self.kicks[1])
        a_int, b_int = self._lanczos_reorth(self._build_mfi(*self.fields[0]), self.initial_state)
        a_cha, b_cha = self._lanczos_reorth(self._build_mfi(*self.fields[1]), self.initial_state)
        times = self.times
        rng = np.random.default_rng(seed)
        k_int, norm_int, _, _ = self._krylov_evolve(a_int, b_int, times, rng)
        k_cha, norm_cha, p_final_cha, col_cha = self._krylov_evolve(a_cha, b_cha, times, rng)

        return QuantumChaosKrylovResult(
            spin_j=self.J,
            qkt_unitarity_err_regular=err_reg,
            qkt_unitarity_err_chaotic=err_cha,
            level_spacing_r_regular=r_reg,
            level_spacing_r_chaotic=r_cha,
            spectral_transition_delta=r_cha - r_reg,
            krylov_norm_err_integrable=float(np.max(np.abs(norm_int - 1.0))),
            krylov_norm_err_chaotic=float(np.max(np.abs(norm_cha - 1.0))),
            krylov_peak_integrable=float(np.max(k_int)),
            krylov_peak_chaotic=float(np.max(k_cha)),
            krylov_final_integrable=float(k_int[-1]),
            krylov_final_chaotic=float(k_cha[-1]),
            born_probs=p_final_cha,
            collapsed_krylov_index=col_cha,
        )


__all__ = ["QuantumChaosKrylovResult", "QuantumChaosKrylovEngine"]
