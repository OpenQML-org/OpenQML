"""HQ-QID v11.0 Genesis — Quantum Time-Crystal Working Memory & Floquet Resonant Recall.

Implements a Subharmonic Floquet Time-Crystal Cognitive Buffer & Krylov-Fragmented Resonant Recall:
- Exact Krylov-fragmented Stark-Ising-NNN Hamiltonian H_frag = bigoplus_k H_frag^(k) with zero
  inter-sector cross-talk (or quadratic Stark suppression under perturbation).
- Exact two-step Floquet unitary U_F = U_kick(eps) U_frag(T) with pi-paired quasienergy modes
  locking subharmonic oscillations rigidly at omega = pi / T under pulse detuning.
- Zero-Softmax toggling-frame Born-rule resonant recall: exact probabilities sum to 1.0 by
  unitarity with no exponential normalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FloquetDTCConfig:
    """Configuration for the Krylov-fragmented Floquet Time-Crystal cognitive buffer."""

    num_sectors: int = 4
    spins_per_sector: int = 4
    period: float = 1.0
    j1_coupling: float = 1.15
    j2_coupling: float = 0.35
    stark_intra: float = 0.65
    stark_inter: float = 4.0
    pulse_detuning: float = 0.05
    leakage_strength: float = 0.0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class SubharmonicSpectrum:
    """Subharmonic Fourier peak diagnostics for a Krylov DTC memory sector."""

    frequencies: np.ndarray
    power_spectrum: np.ndarray
    sfpr_pi_over_T: float
    subharmonic_snr: float
    peak_frequency: float


@dataclass(frozen=True, slots=True)
class RecallResult:
    """Zero-Softmax toggling-frame Born-rule resonant recall output."""

    sector_id: int
    born_probabilities: np.ndarray
    slot_scores: np.ndarray
    top_turn_indices: np.ndarray
    cross_talk_leakage: float


def _max_leakage(trajectory: np.ndarray, sector: slice) -> float:
    """Measure out-of-sector mass directly, even below the precision of 1 - p."""
    left = np.sum(np.abs(trajectory[:, : sector.start]) ** 2, axis=1)
    right = np.sum(np.abs(trajectory[:, sector.stop :]) ** 2, axis=1)
    return float(np.max(left + right, initial=0.0))


def _sector_z_spins(n_s: int) -> np.ndarray:
    """Return (2**n_s, n_s) array of +1/-1 Z-eigenvalues for computational basis states."""
    d = 1 << n_s
    idx = np.arange(d, dtype=np.int64)
    spins = np.empty((d, n_s), dtype=np.float64)
    for j in range(n_s):
        bit = (idx >> (n_s - 1 - j)) & 1
        spins[:, j] = 1.0 - 2.0 * bit
    return spins


def _tensor_power_x_kick(n_s: int, theta: float) -> np.ndarray:
    """Exact (2**n_s, 2**n_s) matrix exp(-i * theta * sum_j X_j) = (cos I - i sin X)^{otimes
    n_s}.
    """
    single = np.array(
        [[np.cos(theta), -1j * np.sin(theta)], [-1j * np.sin(theta), np.cos(theta)]],
        dtype=np.complex128,
    )
    out = single
    for _ in range(n_s - 1):
        out = np.kron(out, single)
    return out


def verify_pi_pairing_spectrum(
    u_floquet_sector: np.ndarray,
    period: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Return max deviation from antipodal (lambda, -lambda) pi/T pairing and sorted
    quasienergies.
    """
    evals = np.linalg.eigvals(u_floquet_sector)
    dists = np.abs(evals[:, None] + evals[None, :])
    max_dev = float(np.max(np.min(dists, axis=1)))
    quasi = np.sort(-np.angle(evals) / float(period))
    return max_dev, quasi


class FloquetTimeCrystalMemory:
    """Krylov-fragmented prethermal Floquet DTC working-memory buffer with Born-rule recall."""

    def __init__(self, config: FloquetDTCConfig = FloquetDTCConfig()) -> None:
        self.config = config
        self.k_sectors = int(config.num_sectors)
        self.n_s = int(config.spins_per_sector)
        self.d_sec = 1 << self.n_s
        self.dim = self.k_sectors * self.d_sec
        self._rng = np.random.default_rng(config.seed)
        self._spins = _sector_z_spins(self.n_s)
        self._z_ord = np.mean(self._spins, axis=1)
        self._h_fields = self._rng.uniform(-0.15, 0.15, size=(self.k_sectors, self.n_s))
        self._stored_keys: dict[int, list[np.ndarray]] = {k: [] for k in range(self.k_sectors)}
        self._sector_states: dict[int, np.ndarray] = {}
        for k in range(self.k_sectors):
            v = np.zeros(self.d_sec, dtype=np.complex128)
            v[0] = 1.0  # |00...0> polarized in K_k^(+)
            self._sector_states[k] = v

    def build_sector_hamiltonian(self, sector_id: int) -> np.ndarray:
        """Exact (d_sec,) diagonal Stark-Ising-NNN eigenvalues for sector k."""
        s = self._spins
        e_diag = np.zeros(self.d_sec, dtype=np.float64)
        if self.n_s >= 2:
            e_diag += self.config.j1_coupling * np.sum(s[:, :-1] * s[:, 1:], axis=1)
        if self.n_s >= 3:
            e_diag += self.config.j2_coupling * np.sum(s[:, :-2] * s[:, 2:], axis=1)
        j_idx = np.arange(self.n_s, dtype=np.float64)
        local_fields = self.config.stark_intra * j_idx + self._h_fields[sector_id]
        e_diag += s @ local_fields
        e_diag += self.config.stark_inter * float(sector_id)
        return e_diag

    def build_floquet_unitary(
        self,
        detuning: float | None = None,
        leakage: float | None = None,
    ) -> np.ndarray:
        """Exact (D, D) complex128 Floquet unitary U_F = U_leak(eta) U_kick(eps) U_frag(T)."""
        eps = self.config.pulse_detuning if detuning is None else float(detuning)
        eta = self.config.leakage_strength if leakage is None else float(leakage)
        theta = 0.5 * np.pi * (1.0 - eps)
        u_kick = _tensor_power_x_kick(self.n_s, theta)
        u_total = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for k in range(self.k_sectors):
            e_k = self.build_sector_hamiltonian(k)
            u_frag_k = np.exp(-1j * self.config.period * e_k)
            u_sec = u_kick * u_frag_k[None, :]
            sl = slice(k * self.d_sec, (k + 1) * self.d_sec)
            u_total[sl, sl] = u_sec

        if abs(eta) > 0.0:
            w = np.zeros((self.dim, self.dim), dtype=np.complex128)
            for k in range(self.k_sectors - 1):
                for j in range(self.d_sec):
                    i0 = k * self.d_sec + j
                    i1 = (k + 1) * self.d_sec + j
                    w[i0, i1] = 1.0
                    w[i1, i0] = 1.0
            evals, evecs = np.linalg.eigh(w)
            u_leak = (evecs * np.exp(-1j * eta * evals)) @ evecs.conj().T
            u_total = u_leak @ u_total
        return u_total

    def sector_projectors(self) -> list[np.ndarray]:
        """Return orthogonal Krylov projectors [P_0, ..., P_{K-1}]."""
        projs: list[np.ndarray] = []
        for k in range(self.k_sectors):
            p = np.zeros((self.dim, self.dim), dtype=np.complex128)
            sl = slice(k * self.d_sec, (k + 1) * self.d_sec)
            p[sl, sl] = np.eye(self.d_sec, dtype=np.complex128)
            projs.append(p)
        return projs

    def encode_turn(
        self,
        sector_id: int,
        embedding: np.ndarray,
        turn_tag: str | None = None,
    ) -> int:
        """Encode normalized vector into K_k^(+) DTC carrier; return slot index."""
        del turn_tag
        half = self.d_sec // 2
        v = np.asarray(embedding, dtype=np.complex128).ravel()
        if v.size < half:
            v = np.pad(v, (0, half - v.size))
        else:
            v = v[:half]
        v = v / max(float(np.linalg.norm(v)), 1e-15)
        full_key = np.zeros(self.d_sec, dtype=np.complex128)
        full_key[:half] = v
        keys = self._stored_keys[sector_id]
        keys.append(full_key)
        # Coherent equal-weight superposition across stored turn keys inside K_k^(+)
        psi_k = np.sum(np.stack(keys, axis=0), axis=0)
        psi_k = psi_k / max(float(np.linalg.norm(psi_k)), 1e-15)
        self._sector_states[sector_id] = psi_k
        return len(keys) - 1

    def evolve_stroboscopic(
        self,
        psi0: np.ndarray,
        num_cycles: int,
        u_floquet: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return trajectory array of shape (num_cycles, D) via exact U_F^m."""
        u_f = self.build_floquet_unitary() if u_floquet is None else u_floquet
        psi = np.asarray(psi0, dtype=np.complex128).ravel()
        psi = psi / max(float(np.linalg.norm(psi)), 1e-15)
        traj = np.empty((num_cycles, self.dim), dtype=np.complex128)
        cur = psi
        for m in range(num_cycles):
            traj[m] = cur
            cur = u_f @ cur
        return traj

    def compute_subharmonic_spectrum(
        self,
        sector_id: int,
        num_cycles: int = 64,
        psi0: np.ndarray | None = None,
        detuning: float | None = None,
    ) -> SubharmonicSpectrum:
        """Evaluate O_k(m), rFFT power spectrum, SFPR at omega = pi/T, and SNR."""
        if psi0 is None:
            psi0_full = np.zeros(self.dim, dtype=np.complex128)
            sl = slice(sector_id * self.d_sec, (sector_id + 1) * self.d_sec)
            psi0_full[sl] = self._sector_states[sector_id]
        else:
            psi0_full = np.asarray(psi0, dtype=np.complex128).ravel()
        u_f = self.build_floquet_unitary(detuning=detuning)
        traj = self.evolve_stroboscopic(psi0_full, num_cycles, u_f)
        sl = slice(sector_id * self.d_sec, (sector_id + 1) * self.d_sec)
        sec_traj = traj[:, sl]
        probs = np.abs(sec_traj) ** 2
        norms = np.maximum(np.sum(probs, axis=1), 1e-15)
        o_m = (probs @ self._z_ord) / norms

        fft_full = np.fft.fft(o_m) / float(num_cycles)
        power_full = np.abs(fft_full) ** 2
        r_pi = num_cycles // 2
        total_pow = float(np.sum(power_full))
        p_pi = float(power_full[r_pi])
        sfpr = p_pi / max(total_pow, 1e-15)
        sidebands = np.delete(power_full, r_pi)
        max_side = float(np.max(sidebands)) if sidebands.size else 1e-15
        snr = p_pi / max(max_side, 1e-15)

        rfft_vals = np.fft.rfft(o_m) / float(num_cycles)
        rfft_pow = np.abs(rfft_vals) ** 2
        freqs = 2.0 * np.pi * np.fft.rfftfreq(num_cycles, d=self.config.period)
        peak_freq = float(freqs[int(np.argmax(rfft_pow))])
        return SubharmonicSpectrum(
            frequencies=freqs,
            power_spectrum=rfft_pow,
            sfpr_pi_over_T=sfpr,
            subharmonic_snr=snr,
            peak_frequency=peak_freq,
        )

    def measure_krylov_isolation(
        self,
        num_cycles: int = 64,
        u_floquet: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Return block_diagonality_error, max_leakage, and cross-talk suppression ratio (dB)."""
        u_f = self.build_floquet_unitary() if u_floquet is None else u_floquet
        off_diag = u_f.copy()
        for k in range(self.k_sectors):
            sl = slice(k * self.d_sec, (k + 1) * self.d_sec)
            off_diag[sl, sl] = 0
        block_err = float(
            np.linalg.norm(off_diag, ord="fro") / max(np.linalg.norm(u_f, ord="fro"), 1e-15)
        )

        max_leak = 0.0
        for k in range(self.k_sectors):
            psi0 = np.zeros(self.dim, dtype=np.complex128)
            sl = slice(k * self.d_sec, (k + 1) * self.d_sec)
            psi0[sl] = self._sector_states[k]
            traj = self.evolve_stroboscopic(psi0, num_cycles, u_f)
            max_leak = max(max_leak, _max_leakage(traj, sl))
        csr_db = float(-10.0 * np.log10(max_leak + 1e-16))
        return {
            "block_diagonality_error": block_err,
            "max_leakage": max_leak,
            "csr_db": csr_db,
        }

    def resonant_recall(
        self,
        sector_id: int,
        query_embedding: np.ndarray,
        num_cycles: int = 32,
        phase_kick: float = np.pi,
    ) -> RecallResult:
        """Execute zero-Softmax toggling-frame Born-rule resonant recall."""
        half = self.d_sec // 2
        q = np.asarray(query_embedding, dtype=np.complex128).ravel()
        if q.size < half:
            q = np.pad(q, (0, half - q.size))
        else:
            q = q[:half]
        q = q / max(float(np.linalg.norm(q)), 1e-15)
        q_sec = np.zeros(self.d_sec, dtype=np.complex128)
        q_sec[:half] = q

        keys = self._stored_keys[sector_id]
        # Build orthonormal completion basis inside sector K_k
        basis_cols: list[np.ndarray] = []
        for kvec in keys:
            w = kvec.copy()
            for b in basis_cols:
                w = w - np.vdot(b, w) * b
            nrm = float(np.linalg.norm(w))
            if nrm > 1e-12:
                basis_cols.append(w / nrm)
        for j in range(self.d_sec):
            if len(basis_cols) == self.d_sec:
                break
            e = np.zeros(self.d_sec, dtype=np.complex128)
            e[j] = 1.0
            for b in basis_cols:
                e = e - np.vdot(b, e) * b
            nrm = float(np.linalg.norm(e))
            if nrm > 1e-12:
                basis_cols.append(e / nrm)
        basis_mat = np.column_stack(basis_cols)  # (d_sec, d_sec) unitary

        # Query-resonant Householder phase-kick + interferometric alignment inside sector
        u_q = np.eye(self.d_sec, dtype=np.complex128) - (
            1.0 - np.exp(1j * float(phase_kick))
        ) * np.outer(q_sec, q_sec.conj())
        psi_k = self._sector_states[sector_id]
        psi_eff_sec = 0.5 * (psi_k - u_q @ psi_k) if abs(np.sin(phase_kick / 2.0)) > 1e-6 else q_sec
        if float(np.linalg.norm(psi_eff_sec)) < 1e-12:
            psi_eff_sec = q_sec
        eff_nrm = float(np.linalg.norm(psi_eff_sec))
        if eff_nrm < 1e-12:
            psi_eff_sec = np.zeros(self.d_sec, dtype=np.complex128)
            psi_eff_sec[0] = 1.0
        else:
            psi_eff_sec = psi_eff_sec / eff_nrm

        psi0_full = np.zeros(self.dim, dtype=np.complex128)
        sl = slice(sector_id * self.d_sec, (sector_id + 1) * self.d_sec)
        psi0_full[sl] = psi_eff_sec

        u_f = self.build_floquet_unitary()
        u_f0 = self.build_floquet_unitary(detuning=0.0, leakage=0.0)
        u_f0_sec = u_f0[sl, sl]

        traj = self.evolve_stroboscopic(psi0_full, num_cycles, u_f)
        cur_basis = basis_mat.copy()
        born_accum = np.zeros(self.d_sec, dtype=np.float64)
        lock_vec = np.zeros(self.d_sec, dtype=np.complex128)
        u_f0_dag_m = np.eye(self.d_sec, dtype=np.complex128)
        max_leak = _max_leakage(traj, sl)

        for m in range(num_cycles):
            sec_state = traj[m, sl]
            overlaps = cur_basis.conj().T @ sec_state
            born_accum += np.abs(overlaps) ** 2
            lock_vec += u_f0_dag_m @ sec_state
            cur_basis = u_f0_sec @ cur_basis
            u_f0_dag_m = u_f0_dag_m @ u_f0_sec.conj().T

        born_probs = born_accum / float(num_cycles)
        lock_vec = lock_vec / float(num_cycles)
        if keys:
            key_mat = np.column_stack(keys)
            cur_keys = key_mat.copy()
            key_accum = np.zeros(len(keys), dtype=np.float64)
            for m in range(num_cycles):
                sec_state = traj[m, sl]
                key_accum += np.abs(cur_keys.conj().T @ sec_state) ** 2
                cur_keys = u_f0_sec @ cur_keys
            slot_scores = key_accum / float(num_cycles)
            top_idx = np.argsort(slot_scores)[::-1]
        else:
            slot_scores = np.array([], dtype=np.float64)
            top_idx = np.array([], dtype=np.int64)

        return RecallResult(
            sector_id=sector_id,
            born_probabilities=born_probs,
            slot_scores=slot_scores,
            top_turn_indices=top_idx,
            cross_talk_leakage=max_leak,
        )


__all__ = [
    "FloquetDTCConfig",
    "SubharmonicSpectrum",
    "RecallResult",
    "FloquetTimeCrystalMemory",
    "verify_pi_pairing_spectrum",
]
