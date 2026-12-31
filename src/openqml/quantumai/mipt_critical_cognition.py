"""Entanglement and reference-qubit retention in monitored Haar circuits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._random import resolve_seed
from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..sim._mps import _validate_mps_truncation_params, mps_factorization_device
from ..sim._mps_trajectory import MPSTrajectory, dense_fits
from ..sim.dense import _FIXED
from ._state_workspace import budget_bytes, require_bytes


@dataclass(frozen=True)
class MIPTStudy:
    """Measurement rates and feedback settings for a pair of monitored circuits."""

    low_rate: float
    high_rate: float
    initial_rate: float
    target_entropy: float
    gain: float
    controller_depth: int
    controller_batch: int

    def __post_init__(self):
        if not 0 <= self.low_rate < self.high_rate <= 1:
            raise ValueError("Require 0 <= low_rate < high_rate <= 1.")
        if not 0 <= self.initial_rate <= 1:
            raise ValueError("initial_rate must be a probability.")
        if not all(np.isfinite(v) and v >= 0 for v in (self.target_entropy, self.gain)):
            raise ValueError("Entropy and gain must be finite and non-negative.")


def _check_run(depth, batch):
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in (depth, batch)
    ):
        raise ValueError("depth and batch must be positive integers.")


@dataclass(frozen=True)
class MIPTCriticalResult:
    """Monitored-circuit trajectory statistics and feedback controller metrics."""

    n_system_qubits: int
    depth: int
    volume_law_s_half: float
    volume_law_s_ancilla: float
    area_law_s_half: float
    area_law_s_ancilla: float
    soc_p_initial: float
    soc_p_final: float
    soc_s_half_final: float
    soc_s_ancilla_final: float
    phase_separation_gap: float


class MIPTCriticalCognitionEngine:
    """Monitored Haar-random circuit MIPT dynamical QEC & SOC memory-horizon engine."""

    def __init__(
        self,
        n_system_qubits: int,
        *,
        backend: str = "auto",
        max_memory_mb: float | None = None,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = None,
        factorization_device: str = "cpu",
    ) -> None:
        self.L = integer(n_system_qubits, "n_system_qubits", 2)
        self.n_qubits = self.L + 1
        self._budget = budget_bytes(max_memory_mb)
        require_bytes(1024 * self.n_qubits, self._budget, "Monitored Haar circuit metadata")
        if backend not in ("auto", "dense", "mps"):
            raise ValidationError("backend must be auto, dense or mps.")
        self.backend = backend
        self.max_bond_dimension = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        _, self.max_discarded_weight = _validate_mps_truncation_params(1, max_discarded_weight)
        self.factorization_device = factorization_device
        if backend == "dense" and (
            self.max_bond_dimension is not None
            or max_discarded_weight is not None
            or factorization_device != "cpu"
        ):
            raise ValidationError("MPS controls require backend='auto' or 'mps'.")
        self.even_bonds = list(range(0, self.L - 1, 2))
        self.odd_bonds = list(range(1, self.L - 1, 2))

    def _dense_admitted(self, batch):
        # Keep room for the gate batch, collapse copies and entropy SVD.
        workspace = self._budget - 2048 * self.n_qubits * batch
        return dense_fits(self.n_qubits, workspace, copies=8 * batch)

    def _use_mps(self, batch):
        fits = self._dense_admitted(batch)
        if self.backend == "dense" and not fits:
            raise ResourceError("Dense monitored Haar circuit exceeds memory; use backend='mps'.")
        return self.backend == "mps" or (
            self.backend == "auto"
            and (
                not fits
                or self.max_bond_dimension is not None
                or self.max_discarded_weight is not None
                or self.factorization_device != "cpu"
            )
        )

    def _simulate_mps(self, depth, batch, seed, p_initial, target=None, kp=0.0):
        """Stream independent realizations through the shared local MPS engine."""
        rng = np.random.default_rng(seed)
        sum_half = sum_reference = sum_p = 0.0
        workspace = self._budget - 2048 * self.n_qubits
        with mps_factorization_device(self.factorization_device):
            for _ in range(batch):
                trajectory = MPSTrajectory(
                    self.n_qubits,
                    workspace,
                    max_bond_dimension=self.max_bond_dimension,
                    max_discarded_weight=self.max_discarded_weight,
                )
                q0 = self.L // 2 - 1
                trajectory.apply((q0,), _FIXED["h"])
                trajectory.apply((q0, self.L), _FIXED["cx"])
                p = p_initial
                for t in range(depth):
                    bonds = self.even_bonds if t % 2 == 0 else self.odd_bonds
                    gates = self.haar_u4_batch(rng, (1, len(bonds)))[0]
                    for q, gate in zip(bonds, gates, strict=True):
                        trajectory.apply((q, q + 1), gate)
                    flags = rng.random(self.L) < p
                    for q in np.flatnonzero(flags):
                        trajectory.measure_z(int(q), rng.random())
                    if target is not None:
                        half = trajectory.entropy(self.L // 2)
                        p = float(np.clip(p + kp * (half - target) / (self.L // 2), 0, 1))
                sum_half += trajectory.entropy(self.L // 2)
                sum_reference += trajectory.entropy(self.L)
                sum_p += p
                del trajectory
        return sum_p / batch, sum_half / batch, sum_reference / batch

    @staticmethod
    def haar_u4_batch(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Sample exact Haar-random U(4) matrices via Mezzadri QR phase normalization."""
        z = (
            rng.standard_normal((*shape, 4, 4)) + 1j * rng.standard_normal((*shape, 4, 4))
        ) / np.sqrt(2.0)
        q_mat, r_mat = np.linalg.qr(z)
        diag = np.diagonal(r_mat, axis1=-2, axis2=-1)
        return q_mat * (diag / np.abs(diag))[..., np.newaxis, :]

    def init_bell_ancilla_batch(self, batch: int) -> np.ndarray:
        """Prepare |0>^{otimes L} with central qubit q0 maximally entangled with ancilla R."""
        batch = integer(batch, "batch", 1)
        if not self._dense_admitted(batch):
            raise ResourceError("Dense Bell-state batch exceeds memory.")
        psi = np.zeros((batch, 1 << self.n_qubits), dtype=np.complex128)
        q0 = self.L // 2 - 1
        psi[:, 0] = 1.0 / np.sqrt(2.0)
        psi[:, (1 << (self.n_qubits - 1 - q0)) | 1] = 1.0 / np.sqrt(2.0)
        return psi

    def apply_brickwall_layer(
        self, psi: np.ndarray, gates: np.ndarray, bonds: list[int]
    ) -> np.ndarray:
        batch = psi.shape[0]
        for g_idx, q1 in enumerate(bonds):
            left = 1 << q1
            right = 1 << (self.n_qubits - q1 - 2)
            view = psi.reshape(batch, left, 4, right)
            psi = np.einsum("bij,bljr->blir", gates[:, g_idx], view, optimize=True).reshape(
                batch, -1
            )
        return psi

    def apply_projective_z_batch(
        self,
        psi: np.ndarray,
        qubit: int,
        meas_mask: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        active = np.flatnonzero(meas_mask)
        if active.size == 0:
            return psi
        left = 1 << qubit
        right = 1 << (self.n_qubits - qubit - 1)
        sub = psi[active].reshape(active.size, left, 2, right)
        p0 = np.clip(np.sum(np.abs(sub[:, :, 0, :]) ** 2, axis=(1, 2)), 0.0, 1.0)
        outcomes = (rng.random(active.size) >= p0).astype(np.int64)
        probs = np.where(outcomes == 0, p0, 1.0 - p0)
        zero_prob = probs < 1e-15
        outcomes = np.where(zero_prob, 1 - outcomes, outcomes)
        probs = np.where(zero_prob, 1.0 - probs, probs)

        out = np.zeros_like(sub)
        idx = np.arange(active.size)
        out[idx, :, outcomes, :] = (
            sub[idx, :, outcomes, :] / np.sqrt(probs)[:, np.newaxis, np.newaxis]
        )
        psi[active] = out.reshape(active.size, -1)
        return psi

    def entropies_batch(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact von Neumann entropies S(L/2) and S(rho_R) in bits."""
        batch = psi.shape[0]
        m_r = psi.reshape(batch, 1 << self.L, 2)
        rho_r = np.einsum("bki,bkj->bij", m_r.conj(), m_r)
        ev_r = np.clip(np.linalg.eigvalsh(rho_r), 0.0, 1.0)
        s_r = -np.sum(np.where(ev_r > 1e-15, ev_r * np.log2(np.maximum(ev_r, 1e-15)), 0.0), axis=-1)

        d_a = 1 << (self.L // 2)
        m_a = psi.reshape(batch, d_a, -1)
        rho_a = np.einsum("bik,bjk->bij", m_a, m_a.conj())
        ev_a = np.clip(np.linalg.eigvalsh(rho_a), 0.0, 1.0)
        s_a = -np.sum(np.where(ev_a > 1e-15, ev_a * np.log2(np.maximum(ev_a, 1e-15)), 0.0), axis=-1)
        return s_a, s_r

    def simulate_phase(
        self, p_meas: float, depth: int, batch: int, seed: int | None = None
    ) -> tuple[float, float]:
        _check_run(depth, batch)
        if not 0 <= p_meas <= 1:
            raise ValueError("p_meas must be a probability.")
        if self._use_mps(batch):
            _, half, reference = self._simulate_mps(depth, batch, seed, p_meas)
            return half, reference
        rng = np.random.default_rng(seed)
        psi = self.init_bell_ancilla_batch(batch)
        for t in range(depth):
            bonds = self.even_bonds if (t & 1) == 0 else self.odd_bonds
            gates = self.haar_u4_batch(rng, (batch, len(bonds)))
            psi = self.apply_brickwall_layer(psi, gates, bonds)
            meas_flags = rng.random((batch, self.L)) < p_meas
            for q in range(self.L):
                psi = self.apply_projective_z_batch(psi, q, meas_flags[:, q], rng)
        s_half, s_r = self.entropies_batch(psi)
        return float(np.mean(s_half)), float(np.mean(s_r))

    def run_soc_horizon_controller(
        self,
        depth: int,
        s_half_target: float,
        p_init: float,
        kp: float,
        batch: int,
        seed: int | None = None,
    ) -> tuple[float, float, float]:
        """Closed-loop SOC controller driving p_t from area-law toward critical horizon."""
        _check_run(depth, batch)
        if (
            not 0 <= p_init <= 1
            or not 0 <= s_half_target <= self.L // 2
            or not np.isfinite(kp)
            or kp < 0
        ):
            raise ValueError("Invalid controller probability, entropy target or gain.")
        if self._use_mps(batch):
            return self._simulate_mps(depth, batch, seed, p_init, s_half_target, kp)
        rng = np.random.default_rng(seed)
        psi = self.init_bell_ancilla_batch(batch)
        p_t = np.full(batch, p_init, dtype=np.float64)
        s_half = np.zeros(batch, dtype=np.float64)
        s_r = np.zeros(batch, dtype=np.float64)
        for t in range(depth):
            bonds = self.even_bonds if (t & 1) == 0 else self.odd_bonds
            gates = self.haar_u4_batch(rng, (batch, len(bonds)))
            psi = self.apply_brickwall_layer(psi, gates, bonds)
            meas_flags = rng.random((batch, self.L)) < p_t[:, np.newaxis]
            for q in range(self.L):
                psi = self.apply_projective_z_batch(psi, q, meas_flags[:, q], rng)
            s_half, s_r = self.entropies_batch(psi)
            err = (s_half - s_half_target) / (self.L // 2)
            p_t = np.clip(p_t + kp * err, 0.0, 1.0)
        return float(np.mean(p_t)), float(np.mean(s_half)), float(np.mean(s_r))

    def run_mipt_audit(
        self, depth: int, batch: int, *, study: MIPTStudy, seed: int | None = None
    ) -> MIPTCriticalResult:
        """Compare the supplied measurement rates and evaluate feedback independently."""
        seed = resolve_seed(seed)
        s_half_vol, s_r_vol = self.simulate_phase(study.low_rate, depth, batch, seed)
        s_half_area, s_r_area = self.simulate_phase(study.high_rate, depth, batch, seed + 1)
        p_final, sh_soc, sr_soc = self.run_soc_horizon_controller(
            study.controller_depth,
            study.target_entropy,
            study.initial_rate,
            study.gain,
            study.controller_batch,
            seed + 2,
        )
        return MIPTCriticalResult(
            n_system_qubits=self.L,
            depth=depth,
            volume_law_s_half=s_half_vol,
            volume_law_s_ancilla=s_r_vol,
            area_law_s_half=s_half_area,
            area_law_s_ancilla=s_r_area,
            soc_p_initial=study.initial_rate,
            soc_p_final=p_final,
            soc_s_half_final=sh_soc,
            soc_s_ancilla_final=sr_soc,
            phase_separation_gap=s_r_vol - s_r_area,
        )


__all__ = ["MIPTStudy", "MIPTCriticalResult", "MIPTCriticalCognitionEngine"]
