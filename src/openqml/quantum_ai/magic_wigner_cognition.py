"""HQ-QID v14.0 Pillar 20: Qutrit (d=3) Discrete Wigner Negativity & Magic Mana Cognition.

Implements exact qutrit (d=3) Heisenberg-Weyl phase-space geometry, discrete Wigner
quasiprobability functions, non-stabilizerness mana M(rho) = log2(sum_u |W_rho(u)|),
Strange / Norrell / T-state magic orbits, exact Clifford symplectic invariance,
depolarizing noise monotonicity, and quasi-stochastic Wigner-negative cognitive
interference with direct Born-rule collapse.

Grounded in 2025-2026 frontier research:
- de Silva & Zurel, arXiv:2612.01428 (Contextuality is not sufficient for magic state distillation)
- Prakash, arXiv:2612.13818 (Contextuality suffices for quantum computation with noncontextual
ancillas)
- Labib & Russo, arXiv:2605.28586 (Stabilizer rank bounds for magic-state orbits)
- Sierant, Valles-Muns & Garcia-Saez, arXiv:2601.07824 (Computing quantum magic of state vectors)
- Lima, Preciado-Rivas & Srivastava, arXiv:2508.15001 (Contextuality from the vacuum)
- Capecci et al., arXiv:2505.17185 (Role of Nonstabilizerness in Quantum Optimization)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MagicWignerResult:
    """Exact phase-space metrics for qutrit discrete Wigner negativity & mana."""

    frame_trace_err: float
    frame_ortho_err: float
    frame_completeness_err: float
    frame_hermiticity_err: float
    mana_zero: float
    mana_plus: float
    mana_strange: float
    mana_norrell: float
    mana_t_state: float
    min_wigner_zero: float
    min_wigner_strange: float
    min_wigner_norrell: float
    min_wigner_t_state: float
    clifford_f3_delta: float
    clifford_s3_delta: float
    depol_strictly_monotone: bool
    depol_vanishes_above_threshold: bool
    min_t3_channel_entry: float
    born_probs: tuple[float, float, float]
    post_collapse_mana: float
    selected_outcome: int


class MagicWignerCognitionEngine:
    """Qutrit (d=3) Wigner-negative quasiprobability cognitive interference engine."""

    def __init__(self) -> None:
        self.d: int = 3
        self.omega: complex = np.exp(2j * np.pi / self.d)
        self.tau: complex = self.omega**2  # omega^{2^{-1} mod 3}

        self.X: np.ndarray = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
        self.Z: np.ndarray = np.diag([1.0, self.omega, self.omega**2]).astype(np.complex128)
        self.F3: np.ndarray = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, self.omega, self.omega**2],
                [1.0, self.omega**2, self.omega],
            ],
            dtype=np.complex128,
        ) / np.sqrt(3.0)
        self.S3: np.ndarray = np.diag([1.0, 1.0, self.omega]).astype(np.complex128)
        self.T3: np.ndarray = np.diag(
            [1.0, np.exp(2j * np.pi / 9.0), np.exp(-2j * np.pi / 9.0)]
        ).astype(np.complex128)

        x_pows = [np.eye(3, dtype=np.complex128), self.X, self.X @ self.X]
        z_pows = [np.eye(3, dtype=np.complex128), self.Z, self.Z @ self.Z]

        self.D: np.ndarray = np.empty((3, 3, 3, 3), dtype=np.complex128)
        for p in range(3):
            for q in range(3):
                self.D[p, q] = (self.tau ** (p * q)) * (x_pows[p] @ z_pows[q])

        self.A0: np.ndarray = np.sum(self.D, axis=(0, 1)) / 3.0
        self.A: np.ndarray = np.einsum("pqij,jk,pqlk->pqil", self.D, self.A0, self.D.conj())
        self.A_flat: np.ndarray = self.A.reshape(9, 3, 3)

    @staticmethod
    def ket_to_rho(psi: np.ndarray) -> np.ndarray:
        vec = np.asarray(psi, dtype=np.complex128).reshape(3)
        vec = vec / np.linalg.norm(vec)
        return np.outer(vec, vec.conj())

    def discrete_wigner(self, rho: np.ndarray) -> np.ndarray:
        """Compute exact 9-component discrete Wigner function W_rho(u) = Tr(A_u rho) / 3."""
        return np.einsum("aij,ji->a", self.A_flat, rho).real / 3.0

    def mana(self, rho: np.ndarray) -> float:
        """Compute exact qutrit mana M(rho) = log2(sum_u |W_rho(u)|)."""
        w = self.discrete_wigner(rho)
        val = float(np.log2(np.sum(np.abs(w))))
        return 0.0 if abs(val) < 1e-14 else val

    def reconstruct_density(self, w: np.ndarray) -> np.ndarray:
        """Reconstruct rho = sum_u W_rho(u) A_u from its phase-space quasiprobability."""
        return np.einsum("a,aij->ij", np.asarray(w, dtype=np.float64), self.A_flat)

    def phase_space_channel(self, unitary: np.ndarray) -> np.ndarray:
        """Compute exact 9x9 real quasi-stochastic transition matrix S_U(v|u)."""
        u_a_ud = np.einsum("ij,ajk,lk->ail", unitary, self.A_flat, unitary.conj())
        return np.einsum("bij,aji->ba", self.A_flat, u_a_ud).real / 3.0

    def verify_frame_axioms(self) -> dict[str, float]:
        """Verify Tr(A_u)=1, Tr(A_u A_v)=3 delta_{uv}, sum_u A_u / 3 = I_3, A_u = A_u^dag."""
        err_trace = float(np.max(np.abs(np.einsum("aii->a", self.A_flat) - 1.0)))
        err_ortho = float(
            np.max(np.abs(np.einsum("aij,bji->ab", self.A_flat, self.A_flat) - 3.0 * np.eye(9)))
        )
        err_compl = float(np.max(np.abs(np.sum(self.A_flat, axis=0) / 3.0 - np.eye(3))))
        err_herm = float(np.max(np.abs(self.A_flat - np.conj(np.swapaxes(self.A_flat, 1, 2)))))
        return {
            "trace_err": err_trace,
            "ortho_err": err_ortho,
            "completeness_err": err_compl,
            "hermiticity_err": err_herm,
        }

    def cognitive_interference_collapse(
        self,
        stimulus: np.ndarray | None = None,
        seed: int = 42,
    ) -> MagicWignerResult:
        """Execute full Wigner-negative non-Clifford interference & Born collapse."""
        axioms = self.verify_frame_axioms()

        rho_0 = self.ket_to_rho(np.array([1.0, 0.0, 0.0]))
        rho_plus = self.ket_to_rho(np.array([1.0, 1.0, 1.0]))
        rho_strange = self.ket_to_rho(np.array([0.0, 1.0, -1.0]))
        rho_norrell = self.ket_to_rho(np.array([-1.0, 2.0, -1.0]))
        rho_t = self.ket_to_rho(self.T3 @ np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0))

        m0 = self.mana(rho_0)
        mp = self.mana(rho_plus)
        ms = self.mana(rho_strange)
        mn = self.mana(rho_norrell)
        mt = self.mana(rho_t)

        f3_delta = abs(self.mana(self.F3 @ rho_strange @ self.F3.conj().T) - ms)
        s3_delta = abs(self.mana(self.S3 @ rho_norrell @ self.S3.conj().T) - mn)

        ps = np.linspace(0.0, 1.0, 21)
        depol_manas = np.array(
            [self.mana((1.0 - p) * rho_strange + p * np.eye(3) / 3.0) for p in ps]
        )
        depol_monotone = bool(np.all(np.diff(depol_manas[:16]) < 0.0))
        depol_vanish = bool(np.all(np.abs(depol_manas[15:]) < 1e-13))

        # Quasi-stochastic cognitive interference: input -> non-Clifford T3 -> Clifford F3
        if stimulus is not None:
            s_vec = np.asarray(stimulus, dtype=np.float64).ravel()
            theta = float(np.sum(np.abs(s_vec))) * 0.15
            u_stim = np.diag([1.0, np.exp(1j * theta), np.exp(-1j * theta)])
            rho_in = u_stim @ rho_plus @ u_stim.conj().T
        else:
            rho_in = rho_plus

        s_t3 = self.phase_space_channel(self.T3)
        s_f3 = self.phase_space_channel(self.F3)
        w_out = s_f3 @ (s_t3 @ self.discrete_wigner(rho_in))
        rho_out = self.reconstruct_density(w_out)

        # Phase-space Born rule collapse onto computational qutrit basis
        projectors = np.array([self.ket_to_rho(np.eye(3)[k]) for k in range(3)])
        w_effects = np.einsum("aij,kji->ka", self.A_flat, projectors).real
        probs = np.clip(w_effects @ w_out, 0.0, 1.0)
        probs = probs / np.sum(probs)

        rng = np.random.default_rng(seed)
        k_sel = int(rng.choice(3, p=probs))
        e_k = projectors[k_sel]
        rho_post = (e_k @ rho_out @ e_k) / max(float(probs[k_sel]), 1e-15)

        return MagicWignerResult(
            frame_trace_err=axioms["trace_err"],
            frame_ortho_err=axioms["ortho_err"],
            frame_completeness_err=axioms["completeness_err"],
            frame_hermiticity_err=axioms["hermiticity_err"],
            mana_zero=m0,
            mana_plus=mp,
            mana_strange=ms,
            mana_norrell=mn,
            mana_t_state=mt,
            min_wigner_zero=float(np.min(self.discrete_wigner(rho_0))),
            min_wigner_strange=float(np.min(self.discrete_wigner(rho_strange))),
            min_wigner_norrell=float(np.min(self.discrete_wigner(rho_norrell))),
            min_wigner_t_state=float(np.min(self.discrete_wigner(rho_t))),
            clifford_f3_delta=float(f3_delta),
            clifford_s3_delta=float(s3_delta),
            depol_strictly_monotone=depol_monotone,
            depol_vanishes_above_threshold=depol_vanish,
            min_t3_channel_entry=float(np.min(s_t3)),
            born_probs=(float(probs[0]), float(probs[1]), float(probs[2])),
            post_collapse_mana=self.mana(rho_post),
            selected_outcome=k_sel,
        )


__all__ = ["MagicWignerResult", "MagicWignerCognitionEngine"]
