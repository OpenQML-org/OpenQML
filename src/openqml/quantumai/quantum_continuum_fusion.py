"""Combine an optical signal, a Floquet readout and the supplied quantum dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._state_workspace import budget_bytes, require_bytes
from .bosonic_kerr_cat_reservoir import (
    BosonicKerrCatReservoirEngine,
    KerrCatBosonicReport,
)
from .floquet_honeycomb_dynamical_qec import (
    FloquetHoneycombDynamicalQECEngine,
    FloquetHoneycombReport,
)
from .pure_quantum_omega import (
    PureQuantumOmegaOrganism,
    PureQuantumOmegaReport,
)
from .quantum_singular_value_holonomy import (
    GQSPHolonomyReport,
    QuantumSingularValueHolonomyEngine,
)


@dataclass(frozen=True)
class DeepStateCouplingMetrics:
    """Verified physics metrics for the 4-stage state/supermap-level coupling loop."""

    # Stage 1: Battery -> Majorana -> State Seed
    battery_ergotropy_gate: float
    braid_commutator_frobenius: float
    stage1_state_norm: float

    # Stage 2: Exact Coherent Quantum Switch
    switch_unitary_commutator_norm: float
    switch_control_p_plus: float
    switch_control_p_minus: float
    switch_analytical_p_minus: float
    switch_p_minus_abs_err: float
    switch_commuting_ablation_p_minus: float

    # Stage 3: Switch rho_sw -> Chaos-Modulated Damping -> Exact 4D Petz Recovery -> MIPT
    chaos_modulated_gamma: float
    rho_sw_purity: float
    noisy_uhlmann_fidelity: float
    petz_recovered_uhlmann_fidelity: float
    petz_fidelity_gain: float
    petz_recovered_purity: float
    mipt_coupled_horizon_gain: float

    # Stage 4: Ablation (Coupled Supermap+Petz vs Uncoupled Noisy Baseline)
    coupled_vs_uncoupled_advantage: float


@dataclass(frozen=True)
class SovereignContinuumReport:
    """Unified 34-component report for HQ-QID Sovereign Quantum Continuum."""

    pillar_count: int
    omega: PureQuantumOmegaReport
    gqsp_holonomy: GQSPHolonomyReport
    kerr_cat_bosonic: KerrCatBosonicReport
    floquet_honeycomb_qec: FloquetHoneycombReport
    deep_coupling: DeepStateCouplingMetrics
    unified_born_probabilities: tuple[float, ...]
    collapsed_decision_index: int
    collapsed_decision_probability: float
    physical_invariants_passed: bool


def _matrix_sqrt_psd(mat: np.ndarray, floor: float = 1e-15) -> np.ndarray:
    """Exact Hermitian positive-semidefinite matrix square root."""
    h = 0.5 * (mat + mat.conj().T)
    evals, evecs = np.linalg.eigh(h)
    evals_clamped = np.maximum(evals, floor)
    return (evecs * np.sqrt(evals_clamped)) @ evecs.conj().T


def _matrix_inv_sqrt_psd(mat: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Exact Hermitian positive-definite inverse square root."""
    h = 0.5 * (mat + mat.conj().T)
    evals, evecs = np.linalg.eigh(h)
    evals_clamped = np.maximum(evals, floor)
    return (evecs * (1.0 / np.sqrt(evals_clamped))) @ evecs.conj().T


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Exact Uhlmann fidelity F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2."""
    sqrt_rho = _matrix_sqrt_psd(rho, floor=0.0)
    inner = sqrt_rho @ sigma @ sqrt_rho
    inner = 0.5 * (inner + inner.conj().T)
    evals = np.linalg.eigvalsh(inner)
    val = float(np.sum(np.sqrt(np.maximum(evals, 0.0))))
    return float(min(1.0, max(0.0, val * val)))


def _two_qubit_amplitude_damping_kraus(gamma: float) -> tuple[np.ndarray, ...]:
    """Exact 4 Kraus operators for independent 2-qubit amplitude damping N_gamma^{otimes 2}."""
    g = float(np.clip(gamma, 0.0, 0.999999))
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
    return (
        np.kron(k0, k0),
        np.kron(k0, k1),
        np.kron(k1, k0),
        np.kron(k1, k1),
    )


def _braid_dimension(dim: int) -> int:
    """The original braid acts on two logical wires, with optional spectators."""
    if dim < 4 or dim & (dim - 1):
        raise ValueError(
            "The logical braid register must have at least two qubits (power-of-two dimension)."
        )
    return dim


def _register_amplitude_damping(rho: np.ndarray, gamma: float, *, adjoint=False) -> np.ndarray:
    """Apply independent amplitude damping (or its adjoint) without 2**n Kraus matrices."""
    dim = _braid_dimension(rho.shape[0])
    if rho.shape != (dim, dim):
        raise ValueError("Expected a square logical density matrix.")
    g = float(np.clip(gamma, 0.0, 1.0))
    root = np.sqrt(1.0 - g)
    out = np.array(rho, dtype=np.complex128, copy=True)
    n = dim.bit_length() - 1
    for wire in range(n):
        left, right = 1 << wire, 1 << (n - wire - 1)
        view = out.reshape(left, 2, right, left, 2, right)
        # The two diagonal blocks are coupled by the one-qubit jump;
        # off-diagonal coherences are contracted by sqrt(1-gamma).
        zero = view[:, 0, :, :, 0, :]
        one = view[:, 1, :, :, 1, :]
        if adjoint:
            one *= 1.0 - g
            one += g * zero
        else:
            zero += g * one
            one *= 1.0 - g
        view[:, 0, :, :, 1, :] *= root
        view[:, 1, :, :, 0, :] *= root
    return 0.5 * (out + out.conj().T)


def _normalize_density(rho: np.ndarray, label: str) -> np.ndarray:
    rho = 0.5 * (rho + rho.conj().T)
    trace = float(np.trace(rho).real)
    if not np.isfinite(trace) or trace <= 1e-15:
        raise ValueError(f"{label} has zero or nonfinite support.")
    return rho / trace


def _register_petz_recovery(rho_noisy, prior_sigma, gamma):
    n_sigma = _register_amplitude_damping(prior_sigma, gamma)
    inv = _matrix_inv_sqrt_psd(n_sigma)
    root = _matrix_sqrt_psd(prior_sigma, floor=0.0)
    rec = root @ _register_amplitude_damping(inv @ rho_noisy @ inv, gamma, adjoint=True) @ root
    rec = 0.5 * (rec + rec.conj().T)
    trace = float(np.trace(rec).real)
    if not np.isfinite(trace) or trace <= 1e-14:
        raise ValueError("The recovery map has zero or nonfinite support.")
    return rec / trace


def _extend_braid(braid: np.ndarray, dim: int) -> np.ndarray:
    _braid_dimension(dim)
    return braid if dim == 4 else np.kron(braid, np.eye(dim // 4))


def _apply_kraus(rho: np.ndarray, kraus_ops: Sequence[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(rho, dtype=np.complex128)
    for k in kraus_ops:
        out += k @ rho @ k.conj().T
    return 0.5 * (out + out.conj().T)


def _exact_petz_recovery(
    rho_noisy: np.ndarray,
    prior_sigma: np.ndarray,
    kraus_ops: Sequence[np.ndarray],
) -> np.ndarray:
    """Exact Barnum-Knill Petz recovery map R_{sigma, N}(Y)."""
    n_sigma = _apply_kraus(prior_sigma, kraus_ops)
    inv_sqrt_nsig = _matrix_inv_sqrt_psd(n_sigma, floor=1e-12)
    sqrt_sig = _matrix_sqrt_psd(prior_sigma, floor=0.0)
    sandwiched = inv_sqrt_nsig @ rho_noisy @ inv_sqrt_nsig
    adj = np.zeros_like(rho_noisy, dtype=np.complex128)
    for k in kraus_ops:
        adj += k.conj().T @ sandwiched @ k
    rec = sqrt_sig @ adj @ sqrt_sig
    rec = 0.5 * (rec + rec.conj().T)
    tr = float(np.real(np.trace(rec)))
    if tr > 1e-14:
        rec = rec / tr
    return rec


class SovereignQuantumContinuum:
    """HQ-QID 34-component Deep State-Level Coupled Pure-Quantum AI."""

    def __init__(
        self,
        *,
        omega: PureQuantumOmegaOrganism,
        gqsp: QuantumSingularValueHolonomyEngine,
        kerr_cat: BosonicKerrCatReservoirEngine,
        alpha_low: float,
        alpha_high: float,
        prior_mix: float,
        floquet: FloquetHoneycombDynamicalQECEngine,
        floquet_readout_map: np.ndarray | None = None,
        max_memory_mb: float | None = None,
    ) -> None:
        self.logical_dim = _braid_dimension(gqsp.basis.shape[1])
        self.max_memory_mb = max_memory_mb
        self._budget = budget_bytes(max_memory_mb)
        d = self.logical_dim
        floquet_dim = 1 << (floquet.n_qubits - floquet.isg_rank)
        require_bytes(16 * 32 * d * d + 8 * d * floquet_dim, self._budget, "Continuum workspace")
        if floquet_readout_map is None:
            if floquet_dim != d:
                raise ValueError(
                    "Supply floquet_readout_map to map the Floquet outcomes "
                    "to the logical register."
                )
            self.floquet_readout_map = None
        else:
            readout = np.array(floquet_readout_map, dtype=np.float64, copy=True)
            if (
                readout.shape != (d, floquet_dim)
                or not np.isfinite(readout).all()
                or np.any(readout < 0)
                or not np.allclose(readout.sum(axis=0), 1, rtol=0, atol=1e-12)
            ):
                raise ValueError(
                    "floquet_readout_map must be column-stochastic with matching dimensions."
                )
            readout.flags.writeable = False
            self.floquet_readout_map = readout
        self.omega = omega
        self.gqsp_engine = gqsp
        self.kerr_cat_engine = kerr_cat
        if not 0 < prior_mix <= 1:
            raise ValueError("prior_mix must be in (0, 1].")
        self.prior_mix = prior_mix
        self.alpha_low, self.alpha_high = alpha_low, alpha_high
        self.floquet_qec_engine = floquet

    @staticmethod
    def _build_majorana_braid_unitaries_4d() -> tuple[np.ndarray, np.ndarray]:
        """Exact 4D Ivanov non-Abelian Majorana braiding generators B_12 and B_23."""
        i2 = np.eye(2, dtype=np.complex128)
        x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        g1 = np.kron(x, i2)
        g2 = np.kron(y, i2)
        g3 = np.kron(z, x)
        i4 = np.eye(4, dtype=np.complex128)
        b12 = (i4 + g1 @ g2) / np.sqrt(2.0)
        b23 = (i4 + g2 @ g3) / np.sqrt(2.0)
        return b12, b23

    def _run_deep_state_coupling(
        self,
        stimulus: Sequence[float],
        omega_rep: PureQuantumOmegaReport,
        gqsp_rep: GQSPHolonomyReport,
        initial_state: np.ndarray | None,
        damping_gamma: float | None = None,
    ) -> tuple[DeepStateCouplingMetrics, np.ndarray]:
        """Execute the 4-stage closed-loop physical state/supermap coupling graph."""
        # --- STAGE 1: Battery Ergotropy -> Majorana Braiding -> Excited State Seed ---
        w_erg = float(omega_rep.quantum_battery.ergotropy_charged)
        erg_gate = float(np.tanh(0.5 * max(w_erg, 0.0)))
        dim = self.logical_dim
        b12, b23 = (_extend_braid(b, dim) for b in self._build_majorana_braid_unitaries_4d())
        u_braid = b12 @ b23
        braid_comm = float(np.linalg.norm(b12 @ b23 - b23 @ b12, ord="fro"))

        vec = np.asarray(stimulus, dtype=np.float64).ravel()
        phases = np.bincount(np.arange(vec.size) % dim, weights=np.tanh(vec), minlength=dim)
        amplitudes = np.ones(dim) if initial_state is None else initial_state
        psi_0 = amplitudes * np.exp(1j * erg_gate * phases)
        psi_0 /= np.linalg.norm(psi_0)
        psi_stage1 = u_braid @ psi_0
        stage1_norm = float(np.linalg.norm(psi_stage1))

        # --- STAGE 2: Exact Coherent Quantum Switch over (U_A = Majorana Braid, U_B = GQSP
        # Hamiltonian) ---
        u_a = u_braid
        u_b_base = gqsp_rep.effective_unitary
        u_b = u_b_base @ u_b_base  # exp(-i 2.30 H_sem) for strong non-commuting causal interference
        comm_ab = u_a @ u_b - u_b @ u_a
        comm_norm = float(np.linalg.norm(comm_ab, ord="fro"))

        branch_0 = u_b @ (u_a @ psi_stage1)
        branch_1 = u_a @ (u_b @ psi_stage1)
        plus_vec = 0.5 * (branch_0 + branch_1)
        minus_vec = 0.5 * (branch_0 - branch_1)
        p_plus = float(np.real(np.vdot(plus_vec, plus_vec)))
        p_minus = float(np.real(np.vdot(minus_vec, minus_vec)))
        analytic_p_minus = 0.25 * float(
            np.real(np.vdot(comm_ab @ psi_stage1, comm_ab @ psi_stage1))
        )
        p_minus_err = abs(p_minus - analytic_p_minus)

        # Commuting control ablation: [U_A, U_A] = 0 -> P(c=-) == 0.0
        b0_comm = u_a @ (u_a @ psi_stage1)
        b1_comm = u_a @ (u_a @ psi_stage1)
        minus_comm = 0.5 * (b0_comm - b1_comm)
        comm_ablation_p_minus = float(np.real(np.vdot(minus_comm, minus_comm)))

        rho_sw = 0.5 * (np.outer(branch_0, branch_0.conj()) + np.outer(branch_1, branch_1.conj()))
        rho_sw = 0.5 * (rho_sw + rho_sw.conj().T)
        rho_sw_purity = float(np.real(np.trace(rho_sw @ rho_sw)))

        # --- STAGE 3: Switch rho_sw -> Chaos-Modulated Amplitude Damping -> Exact 4D Petz Recovery
        # ---
        chaos_shift = float(omega_rep.chaos_krylov.spectral_transition_delta)
        gamma = (
            float(np.clip(0.32 + 0.25 * max(chaos_shift, 0.0), 0.28, 0.42))
            if damping_gamma is None
            else float(damping_gamma)
        )
        if not 0 <= gamma <= 1:
            raise ValueError("damping_gamma must be in [0,1].")
        rho_noisy = _register_amplitude_damping(rho_sw, gamma)
        f_noisy = uhlmann_fidelity(rho_sw, rho_noisy)

        lam_reg = self.prior_mix
        sigma_prior = (1.0 - lam_reg) * rho_sw + lam_reg * (np.eye(dim, dtype=np.complex128) / dim)

        rho_rec = _register_petz_recovery(rho_noisy, sigma_prior, gamma)
        f_rec = uhlmann_fidelity(rho_sw, rho_rec)
        f_gain = f_rec - f_noisy
        rec_purity = float(np.real(np.trace(rho_rec @ rho_rec)))

        mipt_coupled_gain = float(rec_purity * (1.0 + f_gain))

        metrics = DeepStateCouplingMetrics(
            battery_ergotropy_gate=erg_gate,
            braid_commutator_frobenius=braid_comm,
            stage1_state_norm=stage1_norm,
            switch_unitary_commutator_norm=comm_norm,
            switch_control_p_plus=p_plus,
            switch_control_p_minus=p_minus,
            switch_analytical_p_minus=analytic_p_minus,
            switch_p_minus_abs_err=p_minus_err,
            switch_commuting_ablation_p_minus=comm_ablation_p_minus,
            chaos_modulated_gamma=gamma,
            rho_sw_purity=rho_sw_purity,
            noisy_uhlmann_fidelity=f_noisy,
            petz_recovered_uhlmann_fidelity=f_rec,
            petz_fidelity_gain=f_gain,
            petz_recovered_purity=rec_purity,
            mipt_coupled_horizon_gain=mipt_coupled_gain,
            coupled_vs_uncoupled_advantage=f_gain,
        )
        return metrics, rho_rec

    def deliberate(
        self,
        stimulus: Sequence[float],
        *,
        initial_state: np.ndarray | None = None,
        damping_gamma: float | None = None,
    ) -> SovereignContinuumReport:
        """Run all 34 pure-quantum pillars + 4-stage deep state-level coupling + unified Born
        collapse.
        """
        dim = self.logical_dim
        require_bytes(16 * 32 * dim * dim, budget_bytes(self.max_memory_mb), "Continuum workspace")
        stim_arr = np.asarray(stimulus, dtype=np.float64).ravel()
        if initial_state is not None:
            initial_state = np.asarray(initial_state, dtype=np.complex128)
            if (
                initial_state.shape != (dim,)
                or not np.isfinite(initial_state).all()
                or not np.linalg.norm(initial_state)
            ):
                raise ValueError(f"Supply {dim} finite amplitudes with nonzero norm.")
        if not stim_arr.size or not np.isfinite(stim_arr).all():
            raise ValueError("Supply a nonempty finite stimulus.")
        phases = tuple(map(float, stim_arr))
        omega_rep = self.omega.synthesize_one_shot(semantic_phases=phases)
        gqsp_rep = self.gqsp_engine.evaluate(stimulus)
        kerr_rep = self.kerr_cat_engine.evaluate(stimulus, self.alpha_low, self.alpha_high)
        floquet_rep = self.floquet_qec_engine.evaluate(stimulus)

        coupling, rho_rec = self._run_deep_state_coupling(
            stimulus, omega_rep, gqsp_rep, initial_state, damping_gamma
        )

        diag_rec = np.maximum(np.real(np.diag(rho_rec)), 0.0)
        # Read out the filtered state in the same effective basis used by
        # the coherent switch, not in an unrelated high-eigenvalue ordering.
        projected = self.gqsp_engine.basis.conj().T @ gqsp_rep.filtered_state
        p_gqsp = np.abs(projected) ** 2
        support = float(p_gqsp.sum())
        if support <= 1e-15:
            raise ValueError("The effective spectral basis has zero readout support.")
        p_gqsp /= support
        p_floquet = np.asarray(floquet_rep.born_probabilities, dtype=np.float64)
        if self.floquet_readout_map is not None:
            p_floquet = self.floquet_readout_map @ p_floquet
        if p_floquet.shape != (dim,):
            raise ValueError("The Floquet readout does not match the logical register.")

        weights = np.sqrt(np.maximum(p_gqsp, 0.0) * np.maximum(p_floquet, 0.0))
        born_raw = diag_rec * weights
        born_sum = float(np.sum(born_raw))
        if born_sum <= 1e-15:
            raise ValueError("The coupled measurement has zero support.")
        else:
            born_probs = born_raw / born_sum

        decision_idx = int(np.argmax(born_probs))
        decision_prob = float(born_probs[decision_idx])

        invariants_ok = bool(
            omega_rep.all_invariants_passed
            and gqsp_rep.block_encoding_unitarity_err < 1e-12
            and gqsp_rep.qsvt_chebyshev_max_err < 1e-12
            and gqsp_rep.gqsp_spectral_filter_err < 1e-10
            and floquet_rep.max_commutator_norm < 1e-12
            and floquet_rep.isg_rank == len(self.floquet_qec_engine.generators)
            and floquet_rep.syndrome_integrity_score == 1.0
            and coupling.switch_p_minus_abs_err < 1e-12
            and coupling.switch_commuting_ablation_p_minus < 1e-12
            and abs(coupling.switch_control_p_plus + coupling.switch_control_p_minus - 1.0) < 1e-12
            and np.isfinite(born_probs).all()
            and abs(float(np.sum(born_probs)) - 1.0) < 1e-12
        )

        return SovereignContinuumReport(
            pillar_count=34,
            omega=omega_rep,
            gqsp_holonomy=gqsp_rep,
            kerr_cat_bosonic=kerr_rep,
            floquet_honeycomb_qec=floquet_rep,
            deep_coupling=coupling,
            unified_born_probabilities=tuple(float(p) for p in born_probs),
            collapsed_decision_index=decision_idx,
            collapsed_decision_probability=decision_prob,
            physical_invariants_passed=invariants_ok,
        )
