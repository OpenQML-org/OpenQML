"""Optical switches driven by caller-supplied code spaces and physical parameters."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm

from ._state_workspace import budget_bytes, require_bytes


def _dag(mat: np.ndarray) -> np.ndarray:
    return mat.conj().T


def _mat_sqrt_psd(mat: np.ndarray) -> np.ndarray:
    h = 0.5 * (mat + _dag(mat))
    w, v = np.linalg.eigh(h)
    return (v * np.sqrt(np.maximum(w, 0.0))) @ _dag(v)


def _pseudoinv_sqrt(mat: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    h = 0.5 * (mat + _dag(mat))
    w, v = np.linalg.eigh(h)
    inv_s = np.where(w > tol, 1.0 / np.sqrt(np.maximum(w, tol)), 0.0)
    return (v * inv_s) @ _dag(v)


def _uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sr = _mat_sqrt_psd(rho)
    inner = sr @ sigma @ sr
    inner = 0.5 * (inner + _dag(inner))
    w = np.maximum(np.linalg.eigvalsh(inner), 0.0)
    val = float(np.sum(np.sqrt(w)))
    return float(min(1.0, max(0.0, val * val)))


def checked_isometry(code_isometry: np.ndarray, budget: int) -> np.ndarray:
    raw = np.asarray(code_isometry)
    if raw.ndim != 2 or not 2 <= raw.shape[1] <= raw.shape[0]:
        raise ValueError("Expected a tall or square code matrix with at least two columns.")
    require_bytes(16 * raw.size * 5, budget, "Code isometry")
    v = np.array(raw, dtype=np.complex128, copy=True)
    if not np.isfinite(v).all() or not np.allclose(
        _dag(v) @ v, np.eye(v.shape[1]), atol=1e-10, rtol=0
    ):
        raise ValueError("Code columns must be finite and orthonormal.")
    return v


def checked_channel(operators, dim: int, budget: int) -> np.ndarray:
    raw = np.asarray(operators)
    if raw.ndim != 3 or not len(raw) or raw.shape[1:] != (dim, dim):
        raise ValueError(f"Expected a nonempty sequence of {dim} by {dim} Kraus operators.")
    require_bytes(16 * (raw.size + 5 * dim**2), budget, "Noise operators")
    ops = np.array(raw, dtype=np.complex128, copy=True)
    if not np.isfinite(ops).all() or not np.allclose(
        sum(_dag(k) @ k for k in ops), np.eye(dim), atol=1e-10, rtol=0
    ):
        raise ValueError("The supplied Kraus operators must be finite and trace preserving.")
    return ops


class OpticalSwitch:
    """Coherently combine the two orders of a loss channel and a phase channel."""

    def __init__(
        self,
        *,
        code_isometry: np.ndarray,
        alpha: float,
        duration: float,
        kappa_dt: float,
        p_phi: float,
        phase_angle: float,
        gqsp_angles: Sequence[tuple[float, float]],
        initial_phase: float,
        max_memory_mb: float | None = None,
    ) -> None:
        self.max_memory_mb = max_memory_mb
        self._budget = budget_bytes(max_memory_mb)
        self.v_kc = checked_isometry(code_isometry, self._budget)
        self.n_fock, self.d_code = self.v_kc.shape
        self.d_amb = 2 * self.n_fock
        n_fock = self.n_fock
        if not np.isfinite([duration, alpha, kappa_dt, p_phi, phase_angle, initial_phase]).all():
            raise ValueError("Optical parameters must be finite.")
        if duration < 0 or kappa_dt < 0 or not 0 <= p_phi <= 1:
            raise ValueError("Time and loss must be nonnegative and p_phi must lie in [0, 1].")
        # Six switch Kraus operators, two recoveries, their work arrays and
        # an environment reference with six blocks per logical column.
        require_bytes(
            16 * (96 * self.d_amb**2 + 16 * (6 * self.d_code) ** 2) + 96 * len(gqsp_angles),
            self._budget,
            "Optical switch and recovery",
        )
        if np.iscomplexobj(gqsp_angles):
            raise ValueError("GQSP angles must be real.")
        angles = np.asarray(gqsp_angles, dtype=np.float64)
        if (
            angles.ndim != 2
            or angles.shape[1] != 2
            or not len(angles)
            or not np.isfinite(angles).all()
        ):
            raise ValueError("GQSP requires a nonempty sequence of finite theta/phi pairs.")
        self.gqsp_thetas, self.gqsp_phis = angles.T.copy()
        self.gqsp_lam0 = float(initial_phase)

        levels = np.arange(n_fock, dtype=np.float64)
        a = np.diag(np.sqrt(levels[1:]), k=1).astype(np.complex128)
        a_sq = a @ a
        h_kerr = -0.5 * np.diag(levels * (levels - 1)) + 0.5 * alpha**2 * (_dag(a_sq) + a_sq)
        self.u_floq = expm(-1j * duration * h_kerr)
        self.v_0 = np.kron(np.ones((2, 1)) / np.sqrt(2.0), self.u_floq @ self.v_kc)
        self.pi_code = self.v_0 @ _dag(self.v_0)

        decay = np.exp(-0.5 * kappa_dt * levels)
        loss = np.sqrt(kappa_dt) * a * decay
        residual = 1.0 - decay**2 - (np.abs(loss) ** 2).sum(axis=0)
        a_ops = (np.diag(decay), loss, np.diag(np.sqrt(np.maximum(residual, 0.0))))
        b_ops = (
            np.sqrt(1.0 - p_phi) * np.eye(n_fock),
            np.sqrt(p_phi) * np.diag(np.exp(1j * phase_angle * levels)),
        )
        self.p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        self.p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        self.s_ops = [
            np.kron(self.p0, b @ a_op) + np.kron(self.p1, a_op @ b) for a_op in a_ops for b in b_ops
        ]
        self.c_u = np.kron(self.p0, self.u_floq) + np.kron(
            self.p1, np.eye(n_fock, dtype=np.complex128)
        )

        self.w_gqsp = self._build_gqsp_unitary()
        self.f_ops = [self.w_gqsp @ s for s in self.s_ops]
        self.r_petz_ops = self._build_standard_blind_petz(self.f_ops)
        self._initialize_readout()

    def _initialize_readout(self) -> None:
        raise NotImplementedError

    def _embed(self, rho):
        rho = np.asarray(rho, dtype=np.complex128)
        if rho.shape != (self.d_code, self.d_code) or not np.isfinite(rho).all():
            raise ValueError("Expected a finite logical density matrix matching the code.")
        return self.v_0 @ rho @ _dag(self.v_0)

    @staticmethod
    def _r_su2(th: float, ph: float, lm: float) -> np.ndarray:
        return np.array(
            [
                [np.exp(1j * (lm + ph)) * np.cos(th), np.exp(1j * ph) * np.sin(th)],
                [np.exp(1j * lm) * np.sin(th), -np.cos(th)],
            ],
            dtype=np.complex128,
        )

    def _build_gqsp_unitary(self) -> np.ndarray:
        eye_n = np.eye(self.n_fock, dtype=np.complex128)
        w = np.kron(self._r_su2(self.gqsp_thetas[0], self.gqsp_phis[0], self.gqsp_lam0), eye_n)
        for th, ph in zip(self.gqsp_thetas[1:], self.gqsp_phis[1:], strict=False):
            w = np.kron(self._r_su2(th, ph, 0.0), eye_n) @ self.c_u @ w
        return w

    def _build_standard_blind_petz(self, f_ops: Sequence[np.ndarray]) -> list[np.ndarray]:
        sigma_blind = self.pi_code / float(self.d_code)
        e_sigma = sum(f @ sigma_blind @ _dag(f) for f in f_ops)
        e_sigma_inv_sqrt = _pseudoinv_sqrt(e_sigma)
        sigma_sqrt = self.pi_code / np.sqrt(self.d_code)
        r_ops = [sigma_sqrt @ _dag(f) @ e_sigma_inv_sqrt for f in f_ops]
        p_ker = np.eye(self.d_amb, dtype=np.complex128) - sum(_dag(r) @ r for r in r_ops)
        r_ops.append(_mat_sqrt_psd(p_ker))
        return r_ops
