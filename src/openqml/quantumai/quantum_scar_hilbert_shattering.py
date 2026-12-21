"""Revival and entanglement dynamics in the blockaded basis of a periodic PXP chain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes


@dataclass(frozen=True)
class QuantumScarResult:
    """Exact verification metrics for PXP Rydberg quantum many-body scars."""

    chain_length: int
    fibonacci_dim: int
    revival_time: float
    scar_revival_fidelity: float
    thermal_fidelity_at_trev: float
    thermal_mean_late_fidelity: float
    scar_mean_entropy: float
    thermal_mean_entropy: float
    zero_mode_degeneracy: int
    scar_zero_eigenstate_entropy: float
    mid_spectrum_thermal_mean_entropy: float
    born_revival_prob_exact: float
    born_probs: np.ndarray


class QuantumScarMemoryEngine:
    """Rydberg PXP Fibonacci-subspace ETH-immune quantum many-body scar memory."""

    def __init__(
        self,
        chain_length: int,
        *,
        revival_window,
        entropy_times,
        energy_window: float,
        overlap_cutoff: float,
        max_memory_mb=None,
    ) -> None:
        self.L = integer(chain_length, "chain_length", 2)
        if self.L % 2:
            raise ValidationError("The alternating state on a ring requires an even chain length.")
        self.window = np.array(revival_window, dtype=float)
        self.entropy_times = np.array(entropy_times, dtype=float)
        self.energy_window, self.overlap_cutoff = float(energy_window), float(overlap_cutoff)
        if (
            self.window.shape != (2,)
            or not np.isfinite(self.window).all()
            or not 0 <= self.window[0] < self.window[1]
        ):
            raise ValidationError("Supply an ordered nonnegative revival window.")
        if (
            self.entropy_times.ndim != 1
            or not np.isfinite(self.entropy_times).all()
            or not np.any(self.entropy_times >= self.window[0])
        ):
            raise ValidationError("Include entropy samples during or after the revival window.")
        if (
            not np.isfinite(self.energy_window)
            or self.energy_window <= 0
            or not 0 < self.overlap_cutoff <= 1
        ):
            raise ValidationError("Use a positive energy window and an overlap cutoff in (0, 1].")
        self._budget = budget_bytes(max_memory_mb)
        # Count legal ring configurations before constructing even a basis vector.
        prev, dim = 2, 1
        for _ in range(1, self.L):
            prev, dim = dim, prev + dim
            require_bytes(16 * 12 * dim**2, self._budget, "PXP ring")
        self.dim = dim
        # Grow sorted admissible prefixes. Close the periodic edge on the last site.
        states = np.zeros(1, dtype=np.int64)
        for site in range(self.L):
            mask = (1 << site) >> 1
            if site == self.L - 1:
                mask |= 1
            states = np.concatenate((states, states[(states & mask) == 0] | (1 << site)))
        self.basis = states

        h_pxp = np.zeros((self.dim, self.dim), dtype=np.float64)
        idx_all = np.arange(self.dim, dtype=np.int32)
        for i in range(self.L):
            left = (self.basis >> ((i - 1) % self.L)) & 1
            right = (self.basis >> ((i + 1) % self.L)) & 1
            active = (left == 0) & (right == 0)
            h_pxp[np.searchsorted(self.basis, self.basis[active] ^ (1 << i)), idx_all[active]] = 1.0
        self.H_pxp: np.ndarray = h_pxp

        la = self.L // 2
        _, self.inv_L = np.unique(self.basis >> (self.L - la), return_inverse=True)
        _, self.inv_R = np.unique(self.basis & ((1 << (self.L - la)) - 1), return_inverse=True)
        self.nL: int = int(self.inv_L.max()) + 1
        self.nR: int = int(self.inv_R.max()) + 1

    def batch_half_chain_entropy(self, psi_batch: np.ndarray) -> np.ndarray:
        """Compute exact half-chain von Neumann entropy S_A = -Tr(rho_A ln rho_A)."""
        mat = np.zeros((psi_batch.shape[0], self.nL, self.nR), dtype=psi_batch.dtype)
        mat[:, self.inv_L, self.inv_R] = psi_batch
        sv = np.linalg.svd(mat, compute_uv=False)
        pv = sv * sv
        return -np.sum(np.where(pv > 1e-12, pv * np.log(np.maximum(pv, 1e-15)), 0.0), axis=1)

    def run_scar_revival_audit(self, t_max: float, n_steps: int) -> QuantumScarResult:
        """Compare |Z_2> scar revivals vs |0...0> thermalization & verify scar eigenstate tower."""
        n_steps = integer(n_steps, "n_steps", 2)
        if not np.isfinite(t_max) or t_max <= 0:
            raise ValidationError("Use a positive finite end time.")
        require_bytes(
            16 * (12 * self.dim**2 + 8 * self.dim * (len(self.entropy_times) + n_steps)),
            self._budget,
            "PXP revival and entropy grids",
        )
        evals, evecs = np.linalg.eigh(self.H_pxp)

        idx_z2 = int(np.searchsorted(self.basis, int("10" * (self.L // 2), 2)))
        idx_z0 = 0
        c_z2, c_z0 = evecs[idx_z2, :], evecs[idx_z0, :]
        p_z2, p_z0 = c_z2 * c_z2, c_z0 * c_z0

        t_grid = np.linspace(0.0, t_max, n_steps)
        phases = np.exp(-1j * np.outer(t_grid, evals))
        f_z2 = np.abs(phases @ p_z2) ** 2
        f_z0 = np.abs(phases @ p_z0) ** 2

        start, stop = self.window
        rev_win = (t_grid >= start) & (t_grid <= stop)
        if not rev_win.any():
            raise ValidationError("The time grid does not intersect the revival window.")
        rev_idx = int(np.where(rev_win)[0][np.argmax(f_z2[rev_win])])
        t_rev = float(t_grid[rev_idx])
        f_rev_z2 = float(f_z2[rev_idx])

        s_eigen = self.batch_half_chain_entropy(evecs.T)

        t_ent = self.entropy_times
        ph_ent = np.exp(-1j * np.outer(t_ent, evals))
        s_z2_t = self.batch_half_chain_entropy((ph_ent * c_z2) @ evecs.T)
        s_z0_t = self.batch_half_chain_entropy((ph_ent * c_z0) @ evecs.T)

        zero_mask = np.abs(evals) <= self.dim * np.finfo(float).eps * np.max(np.abs(evals))
        psi_z2_zero = evecs[:, zero_mask] @ c_z2[zero_mask]
        p_z2_zero = float(np.dot(psi_z2_zero, psi_z2_zero))
        if p_z2_zero <= np.finfo(float).eps:
            raise ValidationError("The alternating state has no overlap with the zero mode.")
        s_zero_scar = float(
            self.batch_half_chain_entropy((psi_z2_zero / np.sqrt(p_z2_zero))[None, :])[0]
        )

        thermal_mid_mask = (np.abs(evals) < self.energy_window) & (p_z2 < self.overlap_cutoff)
        if not thermal_mid_mask.any():
            raise ValidationError("No eigenstates satisfy the supplied thermal selection.")
        mid_therm_s = float(np.mean(s_eigen[thermal_mid_mask]))

        psi_z2_rev = evecs @ (np.exp(-1j * evals * t_rev) * c_z2)
        probs_rev = np.abs(psi_z2_rev) ** 2
        probs_rev /= np.sum(probs_rev)
        return QuantumScarResult(
            chain_length=self.L,
            fibonacci_dim=self.dim,
            revival_time=t_rev,
            scar_revival_fidelity=f_rev_z2,
            thermal_fidelity_at_trev=float(f_z0[rev_idx]),
            thermal_mean_late_fidelity=float(f_z0[t_grid >= start].mean()),
            scar_mean_entropy=float(s_z2_t[t_ent >= start].mean()),
            thermal_mean_entropy=float(s_z0_t[t_ent >= start].mean()),
            zero_mode_degeneracy=int(np.sum(zero_mask)),
            scar_zero_eigenstate_entropy=s_zero_scar,
            mid_spectrum_thermal_mean_entropy=mid_therm_s,
            born_revival_prob_exact=float(probs_rev[idx_z2]),
            born_probs=probs_rev,
        )


__all__ = ["QuantumScarResult", "QuantumScarMemoryEngine"]
