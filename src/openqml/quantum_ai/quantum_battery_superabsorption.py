"""HQ-QID v15.0 Pillar 26: Collective Quantum Battery Superabsorption & Ergotropy-Gated Cognition.

Implements exact N-qubit collective quantum battery charging and ergotropy extraction:
1. Norm-matched comparison (||H_coll||_op = ||H_par||_op = N*g) of parallel separable
   charging H_par vs 2-body all-to-all LMG collective charging H_LMG vs global N-body
   GHZ-mediating supercharging H_GHZ (achieving exact N-fold quadratic power scaling).
2. Exact spectral-sorting ergotropy W_erg(rho) = Tr(rho H_B) - Tr(rho_passive H_B),
   verifying W_erg > 0 for charged/entangled states and W_erg = 0 for thermal/passive states.
3. Ergotropy-gated quantum cognitive activation unitary + Born-rule collapse.

Grounded in 2025-2026 frontier research:
- Alvarez-Cuartas & Reina, arXiv:2510.26373 (Entanglement and Dynamical Scaling Laws in Quantum
Superabsorption)
- Sisorio, Cappellaro & Dell'Anna, arXiv:2505.17679 (Sparse SYK quantum batteries)
- arXiv:2602.17121 (Boosting the performance of a Lipkin-Meshkov-Glick quantum battery)
- Hadipour & Haseli, arXiv:2602.18192 (Spatial Phase Control of Energy and Ergotropy in Quantum
Batteries)
- Yang et al., arXiv:2605.17700 (Coherence-Enhanced Quantum Battery Charging with Ergotropy
Stabilization)
- Tarboun & Amazioug, arXiv:2610.35734 (Parametrically Enhanced Ergotropy and Charging Power)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantumBatteryResult:
    """Exact verification metrics for collective quantum battery supercharging & ergotropy."""

    n_qubits: int
    norm_par: float
    norm_lmg: float
    norm_ghz: float
    power_par: float
    power_lmg: float
    power_ghz: float
    lmg_power_ratio: float
    ghz_power_ratio: float
    lmg_time_speedup: float
    ghz_time_speedup: float
    ergotropy_charged: float
    ergotropy_entangled: float
    ergotropy_thermal: float
    ergotropy_passive: float
    entangled_activated: bool
    thermal_activated: bool
    born_probs: tuple[float, ...]
    collapsed_outcome: int


class QuantumBatterySuperabsorptionEngine:
    """N-qubit collective quantum battery & ergotropy-gated quantum activation engine."""

    def __init__(self, n_qubits: int = 4, omega: float = 1.0, g: float = 1.0) -> None:
        if n_qubits < 2:
            raise ValueError("n_qubits must be >= 2.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            int(n_qubits),
            exponent_scale=2,
            itemsize=16,
            copies=2,
            label="Quantum battery exact Hamiltonian",
        )
        self.N: int = int(n_qubits)
        self.omega: float = float(omega)
        self.g: float = float(g)
        self.dim: int = 1 << self.N

        i2 = np.eye(2, dtype=np.complex128)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sz = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)

        def _kron_all(ops: list[np.ndarray]) -> np.ndarray:
            res = ops[0]
            for op in ops[1:]:
                res = np.kron(res, op)
            return res

        h_b = np.zeros((self.dim, self.dim), dtype=np.complex128)
        h_par = np.zeros((self.dim, self.dim), dtype=np.complex128)
        jx = np.zeros((self.dim, self.dim), dtype=np.complex128)
        jy = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for i in range(self.N):
            ops_z = [i2] * self.N
            ops_z[i] = sz
            h_b += (self.omega / 2.0) * _kron_all(ops_z)

            ops_x = [i2] * self.N
            ops_x[i] = sx
            kx = _kron_all(ops_x)
            h_par += self.g * kx
            jx += 0.5 * kx

            ops_y = [i2] * self.N
            ops_y[i] = sy
            jy += 0.5 * _kron_all(ops_y)

        self.H_B = h_b
        self.diag_HB = np.real(np.diag(h_b))
        self.H_par = h_par
        self.norm_par = float(np.linalg.norm(h_par, ord=2))

        h_lmg_raw = jx @ jx - jy @ jy
        self.H_lmg = h_lmg_raw * (self.norm_par / float(np.linalg.norm(h_lmg_raw, ord=2)))

        h_ghz = np.zeros((self.dim, self.dim), dtype=np.complex128)
        h_ghz[0, self.dim - 1] = self.norm_par
        h_ghz[self.dim - 1, 0] = self.norm_par
        self.H_ghz = h_ghz

    @staticmethod
    def exact_ergotropy(rho: np.ndarray, h_b: np.ndarray) -> float:
        """Compute exact W_erg(rho) = Tr(rho H_B) - Tr(rho_passive H_B) via spectral sorting."""
        r_desc = np.clip(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))[::-1], 0.0, 1.0)
        e_asc = np.linalg.eigvalsh(0.5 * (h_b + h_b.conj().T))
        e_rho = float(np.real(np.trace(rho @ h_b)))
        e_pas = float(np.dot(r_desc, e_asc))
        val = max(0.0, e_rho - e_pas)
        return 0.0 if val < 1e-13 else val

    def _evolve_charger(self, h_chg: np.ndarray, t_max: float, steps: int = 400):
        psi0 = np.zeros(self.dim, dtype=np.complex128)
        psi0[0] = 1.0
        e0 = float(self.diag_HB[0])
        evals, evecs = np.linalg.eigh(h_chg)
        c0 = evecs.conj().T @ psi0
        ts = np.linspace(1e-4, t_max, steps)
        psis = evecs @ (c0[:, None] * np.exp(-1j * np.outer(evals, ts)))
        energies = np.sum((np.abs(psis) ** 2) * self.diag_HB[:, None], axis=0)
        d_e = energies - e0
        p_avg = d_e / ts
        idx_peak = int(np.argmax(d_e >= 0.999 * np.max(d_e)))
        idx_pmax = int(np.argmax(p_avg))
        return {
            "norm": float(np.linalg.norm(h_chg, ord=2)),
            "tau": float(ts[idx_peak]),
            "p_max_avg": float(p_avg[idx_pmax]),
            "psi_peak": psis[:, idx_peak],
            "psi_half": psis[:, max(1, idx_peak // 2)],
        }

    def run_supercharging_cycle(
        self, theta_act: float = 0.1, seed: int = 7
    ) -> QuantumBatteryResult:
        """Execute norm-matched supercharging comparison, ergotropy audit, & Born collapse."""
        r_par = self._evolve_charger(self.H_par, np.pi / (2.0 * self.g) * 1.05)
        r_lmg = self._evolve_charger(self.H_lmg, np.pi / (2.0 * self.g) * 1.05)
        r_ghz = self._evolve_charger(self.H_ghz, np.pi / (2.0 * self.N * self.g) * 1.2)

        rho_charged = np.outer(r_lmg["psi_peak"], r_lmg["psi_peak"].conj())
        rho_ent = np.outer(r_ghz["psi_half"], r_ghz["psi_half"].conj())
        w_charged = self.exact_ergotropy(rho_charged, self.H_B)
        w_ent = self.exact_ergotropy(rho_ent, self.H_B)

        boltz = np.exp(-1.0 * self.diag_HB)
        rho_thermal = np.diag(boltz / np.sum(boltz)).astype(np.complex128)
        w_thermal = self.exact_ergotropy(rho_thermal, self.H_B)

        order = np.argsort(self.diag_HB)
        pops_sorted = np.linspace(self.dim, 1, self.dim)
        pops_sorted /= np.sum(pops_sorted)
        pops_passive = np.zeros(self.dim)
        pops_passive[order] = pops_sorted
        rho_passive = np.diag(pops_passive).astype(np.complex128)
        w_passive = self.exact_ergotropy(rho_passive, self.H_B)

        # Ergotropy-gated cognitive activation + Born collapse
        h_cog = self.H_lmg / self.norm_par
        ev_c, ec_c = np.linalg.eigh(h_cog)

        def _gate(rho: np.ndarray):
            w_erg = self.exact_ergotropy(rho, self.H_B)
            g_erg = w_erg / (self.N * self.omega)
            activated = bool(g_erg > theta_act)
            if activated:
                u_cog = ec_c @ np.diag(np.exp(-1j * (0.5 * np.pi * g_erg) * ev_c)) @ ec_c.conj().T
                rho_post = u_cog @ rho @ u_cog.conj().T
            else:
                rho_post = rho
            probs = np.clip(np.real(np.diag(rho_post)), 0.0, 1.0)
            probs /= np.sum(probs)
            return activated, probs

        act_ent, probs_ent = _gate(rho_ent)
        act_therm, _ = _gate(rho_thermal)
        rng = np.random.default_rng(seed)
        k_sel = int(rng.choice(self.dim, p=probs_ent))

        return QuantumBatteryResult(
            n_qubits=self.N,
            norm_par=r_par["norm"],
            norm_lmg=r_lmg["norm"],
            norm_ghz=r_ghz["norm"],
            power_par=r_par["p_max_avg"],
            power_lmg=r_lmg["p_max_avg"],
            power_ghz=r_ghz["p_max_avg"],
            lmg_power_ratio=r_lmg["p_max_avg"] / r_par["p_max_avg"],
            ghz_power_ratio=r_ghz["p_max_avg"] / r_par["p_max_avg"],
            lmg_time_speedup=r_par["tau"] / r_lmg["tau"],
            ghz_time_speedup=r_par["tau"] / r_ghz["tau"],
            ergotropy_charged=w_charged,
            ergotropy_entangled=w_ent,
            ergotropy_thermal=w_thermal,
            ergotropy_passive=w_passive,
            entangled_activated=act_ent,
            thermal_activated=act_therm,
            born_probs=tuple(float(x) for x in probs_ent),
            collapsed_outcome=k_sel,
        )


__all__ = ["QuantumBatteryResult", "QuantumBatterySuperabsorptionEngine"]
