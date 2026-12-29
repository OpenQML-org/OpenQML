"""HQ-QID Genesis — Quantum Time-Crystal Working Memory & Floquet Resonant Recall.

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
from scipy.linalg import schur

from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
from ..errors import ValidationError
from ..ir.core import integer
from ..ir.parameters import real
from ._state_workspace import require_bytes


@dataclass(frozen=True, slots=True)
class FloquetDTCConfig:
    """Configuration for the Krylov-fragmented Floquet Time-Crystal cognitive buffer."""

    num_sectors: int
    spins_per_sector: int
    period: float
    j1_coupling: float
    j2_coupling: float
    stark_intra: float
    stark_inter: float
    pulse_detuning: float
    leakage_strength: float
    seed: int | None = None
    local_fields: np.ndarray | tuple[tuple[float, ...], ...] | None = None
    disorder_scale: float = 0.0
    max_memory_mb: float | None = None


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


def floquet_modes(
    propagator: np.ndarray,
    period: float,
    *,
    unitary_tolerance: float = 1e-10,
    max_memory_mb: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered quasienergies and orthonormal complex Schur modes."""
    duration, tolerance = real(period), real(unitary_tolerance)
    matrix = np.asarray(propagator)
    if matrix.ndim != 2 or not len(matrix) or matrix.shape[0] != matrix.shape[1]:
        raise ValidationError("Provide a nonempty square Floquet propagator.")
    if duration <= 0 or tolerance <= 0:
        raise ValidationError("Period and unitary tolerance must be positive.")
    get_compute_kernel().admit(12 * matrix.size, max_memory_mb)
    matrix = np.asarray(matrix, dtype=np.complex128)
    if not np.isfinite(matrix).all():
        raise ValidationError("Floquet propagator must be finite.")
    triangular, vectors = schur(matrix, output="complex")
    spectrum = np.diag(triangular)
    off_diagonal = np.linalg.norm(np.triu(triangular, k=1), ord="fro")
    if off_diagonal > tolerance or np.max(np.abs(np.abs(spectrum) - 1)) > tolerance:
        raise ValidationError("Floquet propagator must be unitary within the supplied tolerance.")
    with np.errstate(over="ignore"):
        energies = -np.angle(spectrum) / duration
    if not np.isfinite(energies).all():
        raise ValidationError("Floquet quasienergies exceed finite precision.")
    order = np.argsort(energies, kind="stable")
    return energies[order], vectors[:, order]


def verify_pi_pairing_spectrum(
    u_floquet_sector: np.ndarray,
    period: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Return the largest distance to an antipodal eigenvalue and quasienergies."""
    quasi, _ = floquet_modes(u_floquet_sector, period)
    phases = np.sort(np.mod(-quasi * period, 2 * np.pi))
    candidates = np.concatenate(([phases[-1] - 2 * np.pi], phases, [phases[0] + 2 * np.pi]))
    antipodes = np.mod(phases + np.pi, 2 * np.pi)
    nearest = np.searchsorted(candidates, antipodes)
    delta = np.minimum(antipodes - candidates[nearest - 1], candidates[nearest] - antipodes)
    return float(np.max(2 * np.sin(delta / 2))), quasi


class FloquetTimeCrystalMemory:
    """Krylov-fragmented prethermal Floquet DTC working-memory buffer with Born-rule recall."""

    def __init__(self, config: FloquetDTCConfig) -> None:
        self.config = config
        self.k_sectors = integer(config.num_sectors, "num_sectors", 1)
        self.n_s = integer(config.spins_per_sector, "spins_per_sector", 1)
        if real(config.period) <= 0:
            raise ValidationError("Floquet period must be positive.")
        for value in (
            config.j1_coupling,
            config.j2_coupling,
            config.stark_intra,
            config.stark_inter,
            config.pulse_detuning,
            config.leakage_strength,
        ):
            real(value)
        scale = real(config.disorder_scale)
        if scale < 0 or (scale and config.local_fields is not None):
            raise ValidationError(
                "Supply either local fields or an explicit nonnegative disorder scale."
            )
        self._budget = check_qubit_memory_budget(
            self.n_s,
            exponent_scale=2,
            copies=8 * self.k_sectors**2,
            max_memory_mb=config.max_memory_mb,
            label="Floquet propagation",
        )
        self.d_sec = 1 << self.n_s
        self.dim = self.k_sectors * self.d_sec
        self._spins = _sector_z_spins(self.n_s)
        self._z_ord = np.mean(self._spins, axis=1)
        shape = (self.k_sectors, self.n_s)
        if config.local_fields is not None:
            if np.iscomplexobj(config.local_fields):
                raise ValidationError("Local fields must be real.")
            fields = np.array(config.local_fields, dtype=float, copy=True)
            if fields.shape != shape or not np.isfinite(fields).all():
                raise ValidationError("Supply a finite field per sector and spin.")
        elif scale:
            fields = np.random.default_rng(config.seed).uniform(-scale, scale, size=shape)
        else:
            fields = np.zeros(shape)
        self._h_fields = fields
        self._stored_keys: dict[int, list[np.ndarray]] = {k: [] for k in range(self.k_sectors)}
        self._sector_states: dict[int, np.ndarray] = {}
        for k in range(self.k_sectors):
            v = np.zeros(self.d_sec, dtype=np.complex128)
            v[0] = 1.0  # |00...0> polarized in K_k^(+)
            self._sector_states[k] = v

    def build_sector_hamiltonian(self, sector_id: int) -> np.ndarray:
        """Exact (d_sec,) diagonal Stark-Ising-NNN eigenvalues for sector k."""
        sector_id = self._sector(sector_id)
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
        eps = self.config.pulse_detuning if detuning is None else real(detuning)
        eta = self.config.leakage_strength if leakage is None else real(leakage)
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
        require_bytes(16 * self.k_sectors * self.dim**2, self._budget, "Sector projectors")
        projs: list[np.ndarray] = []
        for k in range(self.k_sectors):
            p = np.zeros((self.dim, self.dim), dtype=np.complex128)
            sl = slice(k * self.d_sec, (k + 1) * self.d_sec)
            p[sl, sl] = np.eye(self.d_sec, dtype=np.complex128)
            projs.append(p)
        return projs

    def _sector(self, sector_id: int) -> int:
        index = integer(sector_id, "sector_id")
        if index >= self.k_sectors:
            raise ValidationError("Sector index is out of range.")
        return index

    def _carrier(self, embedding: np.ndarray) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.complex128).ravel()
        if not 0 < vector.size <= self.d_sec // 2 or not np.isfinite(vector).all():
            raise ValidationError("Supply a finite nonempty embedding that fits the carrier.")
        scale = float(np.max(np.abs(vector)))
        if not 0 < scale < np.inf:
            raise ValidationError("The embedding must have a finite nonzero norm.")
        scaled = vector / scale
        output = np.zeros(self.d_sec, dtype=np.complex128)
        output[: vector.size] = scaled / np.linalg.norm(scaled)
        return output

    def encode_turn(
        self,
        sector_id: int,
        embedding: np.ndarray,
        turn_tag: str | None = None,
    ) -> int:
        """Encode an embedding into the sector carrier and return its slot."""
        del turn_tag
        sector_id = self._sector(sector_id)
        full_key = self._carrier(embedding)
        keys = self._stored_keys[sector_id]
        count = 1 + sum(map(len, self._stored_keys.values()))
        require_bytes(16 * (8 * self.dim**2 + count * self.d_sec), self._budget, "Floquet keys")
        psi_k = sum(keys, full_key.copy())
        norm = float(np.linalg.norm(psi_k))
        if norm == 0:
            raise ValidationError("The supplied key cancels the sector's coherent state.")
        keys.append(full_key)
        self._sector_states[sector_id] = psi_k / norm
        return len(keys) - 1

    def evolve_stroboscopic(
        self,
        psi0: np.ndarray,
        num_cycles: int,
        u_floquet: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return trajectory array of shape (num_cycles, D) via exact U_F^m."""
        num_cycles = integer(num_cycles, "num_cycles", 1)
        require_bytes(
            16 * (8 * self.dim**2 + num_cycles * self.dim), self._budget, "Floquet trajectory"
        )
        u_f = self.build_floquet_unitary() if u_floquet is None else np.asarray(u_floquet)
        psi = np.asarray(psi0, dtype=np.complex128).ravel()
        if u_f.shape != (self.dim, self.dim) or not np.isfinite(u_f).all():
            raise ValidationError("Floquet propagator shape and values must match the register.")
        if psi.shape != (self.dim,) or not np.isfinite(psi).all():
            raise ValidationError("Initial state must be finite and match the register.")
        norm = float(np.linalg.norm(psi))
        if not 0 < norm < np.inf:
            raise ValidationError("Initial state must have a finite nonzero norm.")
        psi = psi / norm
        traj = np.empty((num_cycles, self.dim), dtype=np.complex128)
        cur = psi
        for m in range(num_cycles):
            traj[m] = cur
            cur = u_f @ cur
        return traj

    def compute_subharmonic_spectrum(
        self,
        sector_id: int,
        num_cycles: int,
        psi0: np.ndarray | None = None,
        detuning: float | None = None,
    ) -> SubharmonicSpectrum:
        """Evaluate O_k(m), rFFT power spectrum, SFPR at omega = pi/T, and SNR."""
        sector_id = self._sector(sector_id)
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
        num_cycles: int,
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
        num_cycles: int,
        phase_kick: float = np.pi,
    ) -> RecallResult:
        """Execute zero-Softmax toggling-frame Born-rule resonant recall."""
        sector_id = self._sector(sector_id)
        phase_kick = real(phase_kick)
        q_sec = self._carrier(query_embedding)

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
    "floquet_modes",
]
