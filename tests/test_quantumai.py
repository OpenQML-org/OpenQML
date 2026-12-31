"""Numerical and integration tests for ``openqml.quantumai``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from openqml import quantumai as qai
from openqml import statevector
from openqml.quantumai import (
    BornDecoderConfig,
    BornRulePOVMDecoder,
    CharacterQuantumEncoder,
    CharacterQuantumVocabulary,
    DirectCollapseConfig,
    DQIDirectCollapseSolver,
    HyperQIQPCircuitHypernetwork,
    LPDOState,
    QuantumEncodingConfig,
    QuantumInterferenceDirectSolver,
    QuantumPositionalEncoder,
    calibrate_robust_shadow_eigenvalues,
    composite_noise_kraus,
    contraction_controlled_init,
    diagnose_barren_plateau,
    estimate_dla_dimension,
    factorized_povm_rem,
    pauli_twirled_diffusion_channel,
    petz_recovery_map,
    robust_classical_shadows_mom,
    zne_extrapolate,
)
from tests._closedloop_inputs import closedloop_studies
from tests._study_inputs import (
    classification,
    closedloop,
    closedloop_readout,
    context_probe,
    cooling,
    optical_code,
    optical_inputs,
    singularity,
    singularity_parameters,
)


@pytest.mark.parametrize("num_qubits", [1, 3])
def test_hardware_efficient_ansatz_exports_to_openqml(num_qubits: int) -> None:
    params = np.random.default_rng(18).normal(size=(2, num_qubits, 3))
    initial = qai.zero_state(num_qubits)
    circuit = qai.export_to_openqml_circuit(params, num_qubits)
    expected = qai.build_hardware_efficient_unitary(params, num_qubits) @ initial
    np.testing.assert_allclose(statevector(circuit, backend="numpy"), expected, atol=1e-12)
    np.testing.assert_allclose(
        qai.apply_hardware_efficient_to_state(initial, params, num_qubits), expected, atol=1e-12
    )


def _assert_valid_density(rho: np.ndarray, tol: float = 1e-6) -> None:
    assert rho.ndim == 2 and rho.shape[0] == rho.shape[1]
    assert np.allclose(rho, rho.conj().T, atol=tol), "Density matrix must be Hermitian"
    assert np.isclose(np.real(np.trace(rho)), 1.0, atol=tol), "Trace must equal 1"
    evals = np.linalg.eigvalsh(rho)
    assert np.min(evals) >= -tol, f"Density matrix must be PSD, got min eval {np.min(evals)}"


@pytest.mark.parametrize("mode", ["unitary", "qrac", "amplitude", "reuploading"])
def test_every_character_encoded_to_valid_quantum_state(mode: str) -> None:
    prompt = "量子AI你好OpenQML!"
    vocab = CharacterQuantumVocabulary().fit_texts([prompt])
    cfg = QuantumEncodingConfig(
        num_qubits=3, encoding_mode=mode, positional_mode="qrope", encoding_layers=2
    )
    encoder = CharacterQuantumEncoder(vocab, cfg, seed=7)
    states = encoder.encode_text(prompt, include_bloch=True)

    assert len(states) == len(prompt)
    for cs in states:
        assert cs.density_matrix is not None
        _assert_valid_density(cs.density_matrix)
        if cs.statevector is not None:
            assert np.isclose(np.linalg.norm(cs.statevector), 1.0, atol=1e-7)
        assert len(cs.bloch_vectors) == cfg.num_qubits


def test_quantum_rope_relative_position_invariance() -> None:
    rope = QuantumPositionalEncoder(num_qubits=3, mode="qrope")
    rng = np.random.default_rng(123)
    q = rng.normal(size=8) + 1j * rng.normal(size=8)
    k = rng.normal(size=8) + 1j * rng.normal(size=8)
    q /= np.linalg.norm(q)
    k /= np.linalg.norm(k)

    ov_1 = np.vdot(rope.apply_to_state(q, 2), rope.apply_to_state(k, 7))
    ov_2 = np.vdot(rope.apply_to_state(q, 10), rope.apply_to_state(k, 15))
    assert np.isclose(ov_1, ov_2, atol=1e-10)


def test_direct_collapse_superposition_entanglement_and_interference() -> None:
    solver = QuantumInterferenceDirectSolver(
        prompt_qubits=3,
        config=DirectCollapseConfig(answer_qubits=4, slot_qubits=2, interference_rounds=3),
        seed=17,
    )
    rho_prompt = np.zeros((8, 8), dtype=np.complex128)
    rho_prompt[0, 0] = 0.7
    rho_prompt[5, 5] = 0.3

    psi_ans, ent_entropy, amp_ratio = solver.evolve_answer_superposition(rho_prompt)
    assert np.isclose(np.linalg.norm(psi_ans), 1.0, atol=1e-9)
    assert amp_ratio > 1.0
    assert ent_entropy >= 0.0
    for rho_s in solver.parallel_slot_densities(psi_ans, num_slots=4):
        _assert_valid_density(rho_s)


def test_born_rule_povm_completeness_and_positivity() -> None:
    decoder = BornRulePOVMDecoder(
        num_qubits=3, vocab_size=25, config=BornDecoderConfig(readout_layers=2), seed=9
    )
    elements = decoder.povm_elements()
    total = np.zeros((8, 8), dtype=np.complex128)
    for e_v in elements:
        assert np.min(np.linalg.eigvalsh(e_v)) >= -1e-9
        total += e_v
    assert np.allclose(total, np.eye(8, dtype=np.complex128), atol=1e-9)


def test_barren_plateau_and_contraction_controlled_init() -> None:
    assert estimate_dla_dimension(3, equivariant=True) < estimate_dla_dimension(
        3, equivariant=False
    )
    report = diagnose_barren_plateau(
        num_qubits=3, layers=3, num_samples=12, seed=42, small_angle_std=0.08
    )
    assert report.small_angle_grad_variance > 0.0
    anchor = np.zeros((4, 3, 3))
    init_p = contraction_controlled_init(anchor, target_kappa=0.6, seed=42)
    assert init_p.shape == anchor.shape


def test_dqi_direct_collapse_and_petz_recovery() -> None:
    """Verify DQI concentrates amplitude above random 0.5 baseline & Petz recovers diffused
    states.
    """
    rng = np.random.default_rng(7)
    b_mat = rng.integers(0, 2, size=(6, 4), dtype=np.uint8)
    x_true = np.array([1, 0, 1, 1], dtype=np.uint8)
    v_vec = (b_mat @ x_true) & 1

    dqi = DQIDirectCollapseSolver(b_mat, v_vec, ell=2)
    psi, _ = dqi.prepare_interference_state()
    assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-9)
    _, _, mean_sat = dqi.sample_direct(num_shots=256, seed=7)
    assert mean_sat > 0.65, f"DQI must beat random 0.50 satisfaction, got {mean_sat:.3f}"

    # Petz Recovery Map exact inversion check on 2-qubit diffused state
    rho0 = np.zeros((4, 4), dtype=np.complex128)
    rho0[0, 0] = 1.0
    rho_noisy = pauli_twirled_diffusion_channel(rho0, num_qubits=2, gamma_t=1.2)
    sigma_ref = 0.85 * rho0 + 0.15 * np.eye(4, dtype=np.complex128) / 4.0
    rho_rec = petz_recovery_map(rho_noisy, sigma_ref, num_qubits=2, gamma_t=1.2)
    _assert_valid_density(rho_rec)
    assert float(np.real(rho_rec[0, 0])) > float(np.real(rho_noisy[0, 0]))


def test_hyperq_64qubit_width_independent_variance() -> None:
    """Verify HyperQ 4-regular IQP runs in O(n) at 64 qubits with constant Var = 1/48."""
    hq = HyperQIQPCircuitHypernetwork(cond_dim=8, num_qubits=64, latent_dim=16, seed=42)
    assert np.isclose(hq.theoretical_gradient_variance(), 1.0 / 48.0, atol=1e-12)
    z_out = hq.analytic_readout(np.ones(8) * 0.3)
    assert z_out.shape == (64,)
    assert np.all(np.abs(z_out) <= 1.0 + 1e-9)


def test_lpdo_32qubit_open_system_scaling() -> None:
    """Verify 32-qubit LPDO open-system Kraus + 2Q entangler preserves Tr(rho) = 1."""
    lpdo = LPDOState(num_qubits=32, chi_max=4, kappa_max=4)
    k_ops = composite_noise_kraus(p_dep=0.02, gamma_ad=0.05)
    # Apply Kraus channel & 2-qubit CZ entangler across 32-qubit chain
    cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    for q in range(0, 31, 2):
        lpdo.apply_gate_2q(q, cz, taper_p=4.0)
    lpdo.apply_kraus_1q(0, k_ops)
    assert np.isclose(lpdo.trace(), 1.0, atol=1e-5)
    z_exp = lpdo.local_z_expectations()
    assert z_exp.shape == (32,)


def test_robust_shadows_zne_and_povm_rem() -> None:
    rng = np.random.default_rng(19)
    # Calibrate X-twirled noiseless eigenvalues (~1/3)
    flips = rng.integers(0, 2, size=(200, 3))
    f_tilde = calibrate_robust_shadow_eigenvalues(flips, flips)
    assert np.allclose(f_tilde, 1.0 / 3.0)

    # Shadow estimate of Z_0 on |000> should be close to +1
    bases = rng.integers(1, 4, size=(300, 3))
    bits = np.where(bases == 3, 0, rng.integers(0, 2, size=(300, 3)))
    paulis = np.array([[3, 0, 0]], dtype=np.int64)
    est = robust_classical_shadows_mom(bases, bits, paulis, f_tilde=f_tilde, n_groups=9)
    assert est[0] > 0.7

    # ZNE Richardson extrapolation on E(lam) = 1.0 - 0.1*lam -> exact 1.0
    zne_val, _ = zne_extrapolate([1.0, 3.0], [0.9, 0.7], mode="richardson")
    assert np.isclose(zne_val, 1.0, atol=1e-9)

    # Factorized POVM-REM recovers exact ideal distribution
    a0 = np.array([[0.95, 0.03], [0.05, 0.97]])
    a1 = np.array([[0.96, 0.04], [0.04, 0.96]])
    ideal = np.array([0.7, 0.1, 0.15, 0.05])
    noisy = np.kron(a0, a1) @ ideal
    mitigated = factorized_povm_rem(noisy, [a0, a1])
    assert np.allclose(mitigated, ideal, atol=1e-6)


# ============================================================================
# SOTA Module Physics & Engineering Verification Tests
# ============================================================================


def test_quantum_entangled_dam_and_exact_qsbp() -> None:
    """Verify single-shot entangled dimer DAM retrieval, CPTP Kraus completeness,
    and exact 1-step QSBP marginal covariance PSD."""
    from openqml.quantumai import QuantumEntangledDAM, exact_qsbp_gaussian_bridge

    singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)
    m1 = np.kron(singlet, singlet)
    m2_raw = m1.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(16)
    m2 = m2_raw - np.vdot(m1, m2_raw) * m1
    m2 /= np.linalg.norm(m2)

    dam = QuantumEntangledDAM(np.stack([m1, m2]), beta=16.0, p_body=4)
    noisy = 0.8 * m1 + 0.2 * m2
    noisy /= np.linalg.norm(noisy)
    res = dam.single_shot_retrieve(noisy)
    assert res.matched_index == 0
    assert res.overlap_fidelities[0] > 0.99

    # Verify CPTP completeness sum K^dag K = I for orthogonal basin projectors
    p1 = np.outer(m1, m1.conj())
    p2 = np.outer(m2, m2.conj())
    kraus = dam.build_single_shot_cptp_kraus([p1, p2])
    completeness = sum(k.conj().T @ k for k in kraus)
    assert np.allclose(completeness, np.eye(16), atol=1e-10)

    # Verify exact 1-step QSBP
    qsbp = exact_qsbp_gaussian_bridge(
        mu0=np.zeros(3),
        sigma0=np.eye(3),
        mu1=np.ones(3),
        sigma1=np.diag([1.2, 0.9, 1.4]),
        t=0.5,
        beta=0.3,
    )
    assert np.allclose(qsbp.mu_t, np.full(3, 0.5))
    assert np.all(np.linalg.eigvalsh(qsbp.sigma_t) > 0.0)


def test_ctqw_multihop_norm_preservation_and_qudit_slot_decoder() -> None:
    """Verify Chebyshev CTQW preserves Frobenius norm (zero oversmoothing) and
    SU(d) qudit decoder produces normalized slot probabilities & valid purities."""
    from openqml.quantumai import CTQWMultiHopReasoner, QuditEntangledSlotDecoder

    adj = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        adj[i, (i + 1) % 6] = 1.0
        adj[(i + 1) % 6, i] = 1.0
    reasoner = CTQWMultiHopReasoner(adj, chebyshev_order=14, phase_clip=3.0)
    psi0 = np.zeros((6, 2), dtype=np.complex128)
    psi0[0, 0] = 1.0
    res = reasoner.reason_multihop(psi0, walk_times=[0.7, 1.0, 0.8])
    assert res.norm_preservation_error < 1e-10
    assert np.isclose(np.sum(res.answer_scores), 1.0, atol=1e-10)

    dec = QuditEntangledSlotDecoder(num_slots=3, qudit_dim=4, seed=5)
    dres = dec.decode(entangle_strength=0.75, prompt_conditioning=None)
    assert dres.vocab_capacity == 64
    assert 0 <= dres.token_index < 64
    for probs, pur in zip(dres.slot_probs, dres.slot_purities, strict=False):
        assert np.isclose(np.sum(probs), 1.0, atol=1e-10)
        assert 0.25 - 1e-6 <= pur <= 1.0 + 1e-6


def test_sld_qfim_bures_natural_grad_and_lie_algebraic_flow() -> None:
    """Verify mixed-state SLD-QFIM symmetry, Uhlmann antisymmetry, Bures step,
    and exact unitarity of su(d) Lie-algebraic unitary flow."""
    from openqml.quantumai import (
        LieAlgebraicUnitaryFlow,
        bures_natural_gradient_step,
        compute_sld_qfim_and_uhlmann,
    )

    rho = np.diag([0.75, 0.25]).astype(np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    drho = np.stack([-1j * (sx @ rho - rho @ sx), -1j * (sy @ rho - rho @ sy)])
    geom = compute_sld_qfim_and_uhlmann(rho, drho)
    assert np.allclose(geom.qfim, geom.qfim.T, atol=1e-10)
    assert np.allclose(geom.uhlmann_curvature, -geom.uhlmann_curvature.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(geom.qfim) >= -1e-10)
    step = bures_natural_gradient_step(np.array([0.2, -0.3]), [geom.qfim], lr=0.05)
    assert step.shape == (2,) and np.all(np.isfinite(step))

    flow = LieAlgebraicUnitaryFlow(np.eye(8, dtype=np.complex128), rank=2)
    assert np.allclose(flow.adapted_unitary(), np.eye(8), atol=1e-12)
    flow.b_mat[:] = 0.1
    u_adapt = flow.adapted_unitary()
    assert np.allclose(u_adapt.conj().T @ u_adapt, np.eye(8), atol=1e-10)
    assert flow.compression_ratio == 0.5


def test_early_ftqc_pauli_frame_and_resource_inputs() -> None:
    """Verify symplectic Pauli-frame Clifford conjugation rules and magic sparsity penalty."""
    from openqml.quantumai import (
        EarlyFTQCProfile,
        PauliFrameTracker,
        estimate_eftqc_resources,
        magic_sparsity_penalty,
    )

    pf = PauliFrameTracker(num_qubits=2)
    pf.inject_pauli(0, x_bit=1, z_bit=0)
    pf.apply_cnot(0, 1)  # X_0 -> X_0 X_1
    assert pf.x_frame.tolist() == [1, 1]
    pf.apply_h(1)  # X_1 -> Z_1
    assert pf.x_frame[1] == 0 and pf.z_frame[1] == 1
    assert pf.tracked_clifford_count == 2

    assert magic_sparsity_penalty(np.array([0.0, np.pi / 2, np.pi])) < 1e-12
    est = estimate_eftqc_resources(
        logical_qubits=8,
        clifford_gates=32,
        rz_angles=np.array([0.0, np.pi / 2, 0.35, 1.1]),
        profile=EarlyFTQCProfile("fixture", "custom", 3, 11, 0.001, 1.0, False),
    )
    assert est.non_clifford_rz_gates == 2
    assert est.expected_rus_injections == 4.0
    assert est.physical_qubits == 8 * 11


# ============================================================================
# Ultimate Frontier Physics & Original Innovation Tests
# ============================================================================
def test_cmf_constant_depth_fanout_exact_equivalence() -> None:
    """Verify O(1)-depth MCM+FF fan-out matches exact unitary reference to 1e-12
    across multiple random ancilla outcomes (zero post-selection)."""
    from openqml.quantumai import cmf_constant_depth_fanout, exact_fanout_reference

    rng = np.random.default_rng(99)
    n_sys = 4
    psi_sys = rng.normal(size=1 << n_sys) + 1j * rng.normal(size=1 << n_sys)
    psi_sys /= np.linalg.norm(psi_sys)

    def ry(t: float) -> np.ndarray:
        return np.array(
            [[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], dtype=np.complex128
        )

    u0 = [ry(0.3), ry(0.7), ry(-0.4)]
    u1 = [ry(-0.8), ry(1.1), ry(0.5)]
    ref = exact_fanout_reference(psi_sys, u0, u1)
    for sd in (1, 2, 3, 4):
        res = cmf_constant_depth_fanout(psi_sys, u0, u1, seed=sd)
        fid = float(np.abs(np.vdot(ref, res.state)) ** 2)
        assert fid > 1.0 - 1e-12
        assert res.quantum_depth == 3


def test_quantum_switch_anticommutator_and_commutator_separation() -> None:
    """Verify Quantum Switch extracts zero commutator for commuting unitaries and
    strictly positive commutator for non-commuting context unitaries."""
    from openqml.quantumai import QuantumSwitchContextFusion

    rng = np.random.default_rng(17)
    sw = QuantumSwitchContextFusion(hilbert_dim=4)
    ua = sw.hermitian_to_unitary(rng.normal(0.0, 0.7, size=(4, 4)))
    ub = sw.hermitian_to_unitary(rng.normal(0.0, 0.7, size=(4, 4)))
    psi = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

    res_same = sw.fuse(ua, ua, psi)
    assert res_same.prob_commutator < 1e-12
    assert np.isclose(res_same.prob_symmetric, 1.0, atol=1e-10)

    res_diff = sw.fuse(ua, ub, psi)
    assert res_diff.prob_commutator > 1e-3
    assert np.isclose(res_diff.prob_symmetric + res_diff.prob_commutator, 1.0, atol=1e-10)


def test_exact_fwht_m2_magic_and_pauli_complexity() -> None:
    """Verify M_2 SRE = 0 for Clifford/GHZ & maximally mixed states,
    M_2(|T>^n) = n * log2(4/3) <= product ceiling, and M_2(Haar) > 0."""
    from openqml.quantumai import (
        audit_quantum_magic,
        exact_m2_mixed_fwht,
        exact_m2_pure_fwht,
        pauli_operator_complexity,
    )

    ghz3 = np.zeros(8, dtype=np.complex128)
    ghz3[0] = ghz3[7] = 1.0 / np.sqrt(2.0)
    assert exact_m2_pure_fwht(ghz3) < 1e-10
    assert exact_m2_mixed_fwht(np.eye(8, dtype=np.complex128) / 8.0) < 1e-10

    t_state = np.array([1.0, np.exp(1j * np.pi / 4.0)], dtype=np.complex128) / np.sqrt(2.0)
    m2_t = exact_m2_pure_fwht(t_state)
    assert np.isclose(m2_t, np.log2(4.0 / 3.0), atol=1e-10)

    rng = np.random.default_rng(31)
    haar = rng.normal(size=16) + 1j * rng.normal(size=16)
    haar /= np.linalg.norm(haar)
    aud = audit_quantum_magic(haar)
    assert aud.is_non_clifford and aud.m2_sre > 1.0

    comp = pauli_operator_complexity(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1, 2, 2, 3]))
    assert np.isclose(comp["W_entanglement"], 2.0) and np.isclose(comp["S4_magic"], 1.0)


def test_fpaa_monotonic_collapse_and_active_inference() -> None:
    """Verify YLC/QSVT FPAA satisfies P_final >= 1 - eps^2 without over-rotation,
    and Hilbert-space Active Inference picks the higher-information-gain observable."""
    from openqml.quantumai import (
        QuantumActiveCausalReasoner,
        ancilla_doubling_collapse,
        fpaa_direct_collapse,
    )

    psi0 = np.full(64, 1.0 / 8.0, dtype=np.complex128)
    mask = np.zeros(64, dtype=bool)
    mask[[5, 19]] = True
    res = fpaa_direct_collapse(psi0, mask, eps=0.05)
    assert res.final_success_prob >= 1.0 - 0.05**2 - 1e-4
    assert res.amplification_gain > 30.0

    p_cert, calls = ancilla_doubling_collapse(float(np.arcsin(np.sqrt(2.0 / 64.0))), 64)
    assert p_cert > 0.92 and calls > 0

    ai = QuantumActiveCausalReasoner()
    rho = np.diag([0.85, 0.15]).astype(np.complex128)
    p_z = [np.diag([1.0, 0.0]).astype(np.complex128), np.diag([0.0, 1.0]).astype(np.complex128)]
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    minus = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    p_x = [np.outer(plus, plus.conj()), np.outer(minus, minus.conj())]
    step = ai.select_active_evidence(rho, [p_z, p_x])
    assert step.expected_information_gains[0] >= step.expected_information_gains[1] - 1e-6


def test_feedback_qrc_and_td_qelm_closed_form() -> None:
    """Verify Feedback-QRC temporal shape and non-AR TD-QELM closed-form ridge fit."""
    from openqml.quantumai import FeedbackQRCAndTDQELM

    rng = np.random.default_rng(11)
    qrc = FeedbackQRCAndTDQELM(
        num_qubits=4, j_coupling=1.0, hx=1.05, hz=0.5, dt=0.8, a_in=0.5, a_fb=1.1
    )
    seq = rng.uniform(-1.0, 1.0, size=(3, 5, 4))
    fb_feats = qrc.extract_feedback_qrc(seq)
    assert fb_feats.shape == (3, 5, 7)

    win = rng.uniform(-1.0, 1.0, size=(32, 4))
    y = np.sin(win[:, 0] + 0.5 * win[:, 1])
    x_feats = qrc.extract_parallel_td_qelm(win)
    qrc.fit_ridge(x_feats, y, lam=1e-3)
    pred = qrc.predict(x_feats).ravel()
    assert float(np.mean((pred - y) ** 2)) < 0.12


# =====================================================================
# Tests: DV-CV Bosonic, Rydberg Blockade, MERA, PT-EP, QEP & MIPT
# =====================================================================


def test_hybrid_dvcv_bosonic_encoder_and_gkp():
    enc = qai.HybridDVCVSemanticEncoder(n_fock=20)
    res_std = enc.encode_text_phase_space("量子全息", kerr_strength=0.4, jc_coupling=0.2, gkp=None)
    res_gkp = enc.encode_text_phase_space(
        "Quantum", kerr_strength=0.4, jc_coupling=0.2, gkp=(0.42, 3)
    )

    assert np.isclose(np.linalg.norm(res_std.state), 1.0, atol=1e-10)
    assert np.isclose(np.linalg.norm(res_gkp.state), 1.0, atol=1e-10)
    assert np.isclose(np.sum(res_std.fock_probabilities), 1.0, atol=1e-10)
    assert res_gkp.mean_photon_number > 0.2
    assert -1.0 <= res_std.qubit_z_expectation <= 1.0


def test_rydberg_blockade_mis_and_qrc():
    # 5-atom chain with spacing 6.0 um (< R_b ~ 9.76 um at Omega = 2*pi*1.0 MHz)
    # Exact MIS of a 5-vertex path graph is 10101 (size 3, zero blockade violations)
    coords = np.array([[i * 6.0, 0.0] for i in range(5)], dtype=np.float64)
    solver = qai.RydbergBlockadeDirectSolver(coords)
    res = solver.solve_mis_direct(omega=2.0 * np.pi * 1.0, detuning=2.0 * np.pi * 3.0)

    assert res.blockade_violations == 0
    assert res.independent_set_size == 3
    assert res.best_bitstring == "10101"
    assert res.best_probability > 0.7

    feats = solver.extract_qrc_features(np.array([0.2, -0.4, 0.7, -0.1, 0.5]))
    assert feats.shape == (5 + 10,)
    assert np.all(feats >= -1e-9) and np.all(feats <= 1.0 + 1e-9)


def test_isometric_quantum_mera_tree():
    mera = qai.IsometricQuantumMERATree(num_sites=16, bond_dim=2, seed=42)
    rng = np.random.default_rng(123)
    sites = rng.normal(size=(16, 2)) + 1j * rng.normal(size=(16, 2))
    sites /= np.linalg.norm(sites, axis=1, keepdims=True)
    res = mera.compress(sites)

    assert res.num_layers == 4  # log2(16) = 4
    assert res.max_isometry_error < 1e-12
    assert np.isclose(np.linalg.norm(res.root_state), 1.0, atol=1e-10)


def test_pt_symmetric_ep_amplifier_and_biorthogonal():
    # Fast orthogonalization of two initially non-orthogonal states (overlap = sin(pi/3) = 0.866)
    res = qai.PTSymmetricEPAmplifier.fast_orthogonalize(
        theta=np.pi / 3.0, J=1.0, Gamma=0.85, t_max=4.0, n_grid=300
    )
    assert res.regime == "PT-symmetric"
    assert res.initial_overlap > 0.49
    assert res.final_overlap < 0.05

    # 3rd-order Jordan EP splitting: |lambda| == eps^(1/3)
    eps = 1e-6
    evals = qai.PTSymmetricEPAmplifier.ep_jordan_splitting(eps, order=3)
    assert np.allclose(np.abs(evals), eps ** (1.0 / 3.0), rtol=1e-5)

    # Self-consistent biorthogonal variance minimization on non-Hermitian H = -sx - 0.6i sz
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H_nh = -1.0 * sx - 0.6j * sz
    bio = qai.PTSymmetricEPAmplifier.solve_biorthogonal_eigenstate(H_nh, steps=300, lr=0.1)
    assert bio.biorthogonal_variance < 1e-8
    assert np.isclose(abs(bio.eigenvalue), 0.8, atol=1e-3)


def test_quantum_equilibrium_propagation_matches_exact_fd():
    for temp in (0.0, 0.5):
        trainer = qai.QuantumEquilibriumPropTrainer(
            n_qubits=5,
            input_sites=(0,),
            output_sites=(3, 4),
            temperature=temp,
            seed=7,
            coupling_j=1.0,
        )
        x = np.array([0.65])
        y_tgt = np.array([0.25, -0.35])
        res = trainer.qep_gradient(x, y_tgt, beta=1e-5, symmetric=True)
        assert res.num_equilibrium_preps == 3

        # Exact finite-difference reference
        eps = 1e-6
        g_fd = np.zeros_like(trainer.theta)
        for j in range(len(trainer.theta)):
            for sgn in (+1.0, -1.0):
                th = trainer.theta.copy()
                th[j] += sgn * eps
                y_s = trainer.equilibrium_expectations(
                    trainer.build_hamiltonian(x, th), trainer.O_out
                )
                g_fd[j] += sgn * (0.5 * float(np.sum((y_s - y_tgt) ** 2))) / (2.0 * eps)

        assert np.max(np.abs(res.qep_grad - g_fd)) < 1e-7


def test_mipt_memory_anyonic_kernel_and_qtde_hodge():
    # MIPT: low monitoring rate retains higher bipartite entanglement than high monitoring rate
    low_p = qai.MonitoredMIPTMemory(n_qubits=6, depth=4, p_meas=0.0, seed=11, p_forget=0.0)
    high_p = qai.MonitoredMIPTMemory(n_qubits=6, depth=4, p_meas=0.95, seed=11, p_forget=0.0)
    ent_low = np.mean([low_p.run_trajectory(seed=s).bipartite_entropy for s in range(6)])
    ent_high = np.mean([high_p.run_trajectory(seed=s).bipartite_entropy for s in range(6)])
    assert ent_low > ent_high + 0.3

    # Anyonic fractional-statistics kernel: bosonic (phi=0) vs anyonic (phi=pi/2) vs fermionic
    # (phi=pi)
    rng = np.random.default_rng(5)
    u_i = qai.skew_hermitian_unitary(rng.normal(size=(4, 4)), rng.normal(size=(4, 4)))
    u_j = qai.skew_hermitian_unitary(rng.normal(size=(4, 4)), rng.normal(size=(4, 4)))
    k_boson = qai.anyonic_quantum_kernel_entry(u_i, u_j, modes=(0, 1, 2), exchange_phase=0.0)
    k_anyon = qai.anyonic_quantum_kernel_entry(
        u_i, u_j, modes=(0, 1, 2), exchange_phase=np.pi / 2.0
    )
    k_ferm = qai.anyonic_quantum_kernel_entry(u_i, u_j, modes=(0, 1, 2), exchange_phase=np.pi)
    assert k_boson >= 0.0 and k_anyon >= 0.0 and k_ferm >= 0.0
    assert abs(k_boson - k_ferm) > 1e-4

    # QTDE Hodge Laplacian of a 4-cycle graph (Betti_0 = 1 connected component)
    L0 = np.array(
        [[2, -1, 0, -1], [-1, 2, -1, 0], [0, -1, 2, -1], [-1, 0, -1, 2]],
        dtype=np.float64,
    )
    qtde = qai.qtde_hodge_laplacian_features(L0, times=np.linspace(0.0, 2.0, 5))
    assert qtde.betti_number == 1
    assert np.isclose(qtde.harmonic_weight, 1.0, atol=1e-10)


# =====================================================================
# Tests: ZX-MBQC, PXP Scars, Floquet DTC, Gauge DLA, QOT & QIB
# =====================================================================


def test_zx_simplifier_gflow_and_fbqc_fusion():
    # 5-node linear graph with boundary {0, 4}, interior Clifford spiders at 1, 2, 3
    adj = np.zeros((5, 5), dtype=np.uint8)
    for i in range(4):
        adj[i, i + 1] = adj[i + 1, i] = 1
    phases = np.array([0.0, 0.5 * np.pi, 0.0, 0.0, 0.0], dtype=np.float64)
    zx = qai.GraphLikeZXSimplifier(adj, phases, boundary={0, 4})
    res = zx.simplify_clifford_interior()
    assert res.lc_eliminations >= 1
    assert res.remaining_nodes < res.initial_nodes

    # Pauli gadget fusion: 4 gadgets -> 2 unique supports (one cancels completely)
    supports = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 1, 1]], dtype=np.uint8)
    angles = np.array([0.25 * np.pi, 0.25 * np.pi, 0.25 * np.pi, -0.25 * np.pi], dtype=np.float64)
    fused = qai.GraphLikeZXSimplifier.fuse_pauli_gadgets(supports, angles)
    assert fused.fused_gadgets == 1
    assert np.isclose(fused.fused_angles[0], 0.5 * np.pi, atol=1e-10)
    assert fused.additive_magic_bound < 1e-10  # pi/2 is Clifford => zero magic

    # XY-plane gflow on 4-qubit linear cluster state: inputs={0}, outputs={3}
    adj4 = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.uint8)
    gf = qai.find_xy_gflow(adj4, inputs={0}, outputs={3})
    assert gf is not None
    assert gf.measurement_depth == 3
    adapted = qai.adaptive_angles_from_gflow(
        adj4, gf.correction_map, np.array([0.2, 0.3, 0.4, 0.0]), np.array([1, 0, 1, 0])
    )
    assert adapted.shape == (4,)

    # Photonic FBQC Type-II Bell fusion on two Bell pairs |Phi+> x |Phi+> -> entanglement swapping!
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    psi4 = np.kron(bell, bell)
    post, prob = qai.type_ii_fusion_project(
        psi4, q1=1, q2=2, n_qubits=4, outcome_xx=0, outcome_zz=0
    )
    assert np.isclose(prob, 0.25, atol=1e-10)
    assert np.isclose(np.abs(np.vdot(bell, post)), 1.0, atol=1e-10)


def test_pxp_quantum_scars_and_floquet_dtc():
    scar = qai.PXPQuantumScarMemory(n_qubits=8, pbc=True)
    res = scar.simulate_neel_revivals(t_max=7.0, n_steps=71)
    assert res.first_revival_fidelity > 0.65
    assert res.subsystem_backflow > 0.3

    dtc = qai.FloquetDTCReservoir(n_qubits=6, g=0.49 * np.pi)
    sub = dtc.evolve_subharmonic(np.zeros(6), n_cycles=12)
    assert sub.subharmonic_alternation_score > 0.85
    assert sub.features.shape[0] > 0


def test_group_and_z2_gauge_equivariant_dla():
    # SU(2)-equivariant 4-qubit Heisenberg chain vs. full su(16) (dim=255)
    heis = [qai.su2_swap_generator(4, i, i + 1) for i in range(3)]
    dla_heis = qai.compute_exact_dla_dim(heis, max_dim=128)
    assert dla_heis < 30  # Strictly polynomial / tiny compared to 255

    # Z2 lattice gauge equivariance audit (2 sites -> 4 qubits)
    audit = qai.audit_z2_gauge_equivariance(n_sites=2, seed=7)
    assert audit.max_gauss_commutator < 1e-12
    assert audit.equivariant_dla_dim < audit.unstructured_hea_dim_upper


def test_entropic_qot_and_lindblad_bkm():
    rho = np.array([[0.75, 0.15 + 0.05j], [0.15 - 0.05j, 0.25]], dtype=np.complex128)
    sigma = np.array([[0.30, -0.10j], [0.10j, 0.70]], dtype=np.complex128)
    # Swap-like quantum cost matrix C = I - SWAP/2
    C = np.eye(4, dtype=np.complex128) - 0.5 * np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
    )
    qot = qai.entropic_qot_dual_block_ascent(rho, sigma, C, eps=0.2, max_iter=600, tol=1e-6)
    assert qot.marginal_error < 1e-5
    assert np.isclose(np.real(np.trace(qot.coupling)), 1.0, atol=1e-4)

    # Lindblad BKM entropy production >= 0 (Second Law)
    H = np.diag([0.0, 1.0]).astype(np.complex128)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sp = sm.conj().T
    beta = 1.0
    bkm = qai.lindblad_bkm_entropy_production(
        rho, H, [sm, sp], [1.0, np.exp(-beta)], [-1.0, 1.0], beta=beta
    )
    assert bkm.entropy_production_rate >= -1e-10
    assert bkm.bkm_dissipation >= -1e-10


def test_qib_landauer_and_iterative_petz_recovery():
    # 4 classical inputs -> 2 quantum target states (2 clusters)
    s0 = np.array([[0.92, 0.0], [0.0, 0.08]], dtype=np.complex128)
    s1 = np.array([[0.08, 0.0], [0.0, 0.92]], dtype=np.complex128)
    qib = qai.qib_cq_bottleneck_solver(np.full(4, 0.25), [s0, s0, s1, s1], dim_z=2, beta=6.0)
    assert qib.holevo_info_zy > 0.35
    assert qib.mutual_info_xz <= np.log(2.0) + 1e-6

    # Generalized Landauer QID bound
    qid = qai.qid_landauer_bound(
        np.array([0.5, 0.5]),
        [s0, s1],
        np.array([0.5, 0.5]),
        [0.5 * (s0 + s1), 0.5 * (s0 + s1)],
        s0,
        0.5 * (s0 + s1),
    )
    assert qid.quantum_info_dissipation_chi_d > 0.0

    # Prior-free Iterative Petz Recovery (IPR) on depolarized pure state |0><0|
    p = 0.25
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    kraus = [
        np.sqrt(1.0 - 0.75 * p) * I2,
        np.sqrt(p / 4.0) * X2,
        np.sqrt(p / 4.0) * Y2,
        np.sqrt(p / 4.0) * Z2,
    ]
    psi0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho_noisy = sum(K @ psi0 @ K.conj().T for K in kraus)
    f_noisy = float(np.real(rho_noisy[0, 0]))
    rho_ipr = qai.iterative_petz_recovery(rho_noisy, kraus, steps=8)
    f_ipr = float(np.real(rho_ipr[0, 0]))
    assert f_ipr > f_noisy + 0.08


def test_symmetric_qsp_and_trig_activation() -> None:
    """Symmetric QSP fits odd nonlinear activations; photonic trig QSP outputs bounded
    probabilities.
    """
    fit = qai.fit_symmetric_qsp_phases(
        lambda x: 0.7 * np.tanh(2.0 * x),
        degree=7,
        scale=1.0,
        n_pts=48,
        maxiter=250,
    )
    assert fit.degree == 7
    assert fit.phases.shape == (8,)
    assert np.allclose(fit.phases, fit.phases[::-1], atol=1e-12)
    assert fit.max_abs_error < 0.05

    x_grid = np.linspace(-1.0, 1.0, 17)
    U = qai.qsp_unitary(x_grid, fit.phases)
    assert U.shape == (17, 2, 2)
    eye = np.broadcast_to(np.eye(2), (17, 2, 2))
    assert np.allclose(np.einsum("nij,nkj->nik", U, U.conj()), eye, atol=1e-11)

    thetas = np.array([0.4, -0.7, 0.9, -0.3])
    phis = np.array([0.2, 0.5, -0.4, 0.1])
    y_trig = qai.trig_qsp_activation(x_grid, thetas, phis)
    assert y_trig.shape == x_grid.shape
    assert np.all((y_trig >= -1e-12) & (y_trig <= 1.0 + 1e-12))


def test_lchs_acl_ft_and_schrodingerisation_nonunitary_dynamics() -> None:
    """LCHS (ACL & FT kernels) and Schrodingerisation match exact exp(-t*A) u0."""
    A = np.array(
        [
            [0.8, 0.15j, -0.1, 0.0],
            [-0.15j, 1.2, 0.2j, -0.05],
            [-0.1, -0.2j, 0.9, 0.1j],
            [0.0, -0.05, -0.1j, 1.5],
        ],
        dtype=np.complex128,
    )
    u0 = np.array([0.6, -0.3 + 0.2j, 0.5, 0.4 - 0.1j], dtype=np.complex128)
    u0 = u0 / np.linalg.norm(u0)

    res_acl = qai.lchs_nonunitary_evolve(A, u0, t=0.6, kernel="acl", cutoff_r=18.0, n_quad=181)
    res_ft = qai.lchs_nonunitary_evolve(
        A, u0, t=0.6, kernel="ft_gaussian", cutoff_r=16.0, n_quad=181
    )
    res_sch = qai.schrodingerise_nonunitary_evolve(A, u0, t=0.6, xi_max=10.0, n_xi=256)

    assert res_acl.l2_error_vs_exact < 2e-3
    assert res_ft.l2_error_vs_exact < 5e-3
    assert res_sch.l2_error_vs_exact < 5e-2
    assert res_acl.state.shape == (4,)
    assert res_sch.num_unitary_modes == 256


def test_ibm_gross_bb_code_and_relay_bp_osd0_decoding() -> None:
    """IBM [[144,12,12]] Gross BB code satisfies CSS commutativity and decodes multi-qubit
    errors.
    """
    spec = qai.build_bivariate_bicycle_code(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))
    )
    assert spec.n_physical == 144
    assert spec.k_logical == 12
    assert spec.check_weight == 6
    assert spec.css_commuting is True
    assert spec.h_x.shape == (72, 144)
    assert spec.h_z.shape == (72, 144)

    err_true = np.zeros(144, dtype=np.uint8)
    err_true[[3, 41, 97]] = 1
    syndrome = ((spec.h_z @ err_true) % 2).astype(np.uint8)
    dec = qai.relay_bp_osd0_decode(
        spec.h_z, syndrome, p_err=0.02, max_iter=35, seed=7, alpha=0.75, gamma_range=(-0.25, 0.95)
    )
    assert dec.syndrome_matched is True
    assert dec.error_weight <= 6


def _example_isometry():
    word = "XZZXI"
    return qai.build_stabilizer_isometry([word[-i:] + word[:-i] for i in range(4)])


def test_holographic_happy_perfect_tensor_rt_flm_and_erasure() -> None:
    """HaPPY [[5,1,3]] tensor is a 6-leg perfect tensor satisfying RT=1 bit, FLM=2 bits, and
    erasure recovery.
    """
    T = _example_isometry().T.reshape((2,) * 6)
    assert T.shape == (2, 2, 2, 2, 2, 2)
    assert qai.verify_perfect_tensor(T) is True

    flm = qai.verify_holographic_entropies(T, range(4))
    assert flm.is_perfect_tensor is True
    assert abs(flm.rt_product_entropy_bits - 1.0) < 1e-9
    assert abs(flm.flm_bell_entropy_bits - 2.0) < 1e-9
    assert abs(flm.bulk_entropy_contribution - 1.0) < 1e-9

    # [[5,1,3]] stabilizer checks in symplectic [X | Z] form (4x10)
    # XZZXI, IXZZX, XIXZZ, ZXIXZ
    h_symp = np.array(
        [
            [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    logical_x = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.uint8)
    ok_2, rec_2 = qai.holographic_erasure_decode(h_symp, logical_x, erased_qubits=[0, 2])
    assert ok_2 is True and rec_2 is not None
    # On erased qubits [0, 2], reconstructed logical X has zero support
    assert rec_2[0] == 0 and rec_2[2] == 0 and rec_2[5] == 0 and rec_2[7] == 0


def test_peres_mermin_contextuality_witness() -> None:
    """State-independent Peres-Mermin witness achieves ideal Q=6 > classical 4 on maximally mixed
    state.
    """
    res = qai.verify_peres_mermin_contextuality(rho=None, depolarizing_p=0.023)
    assert res.contexts_all_commute is True
    assert abs(res.classical_nchv_bound - 4.0) < 1e-12
    assert abs(res.quantum_ideal_value - 6.0) < 1e-11
    assert res.quantum_noisy_value > 5.0
    assert res.quantum_advantage_margin > 1.0


def test_quantum_memristor_hysteresis_and_sqs_spiking_neuron() -> None:
    """Photonic quantum memristor exhibits pinched hysteresis; SQS neuron outputs spikes and valid
    density matrix.
    """
    hyst = qai.simulate_memristor_hysteresis(
        cell=qai.QuantumMemristorCell(0.5, 0.15, 0.1, 0.85, (0.05, 0.95)),
        omega=1.0,
        steps_per_cycle=240,
        n_cycles=3,
    )
    assert hyst.hysteresis_area > 1e-3
    assert hyst.origin_pinch_error < 1e-2

    z_in = np.array([0.8, -0.5], dtype=np.float64)
    rho_mem = np.eye(2, dtype=np.complex128) / 2.0
    rng = np.random.default_rng(11)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    h_pqc = 0.5 * (M + M.conj().T)
    step = qai.sqs_spiking_neuron_step(z_in, rho_mem, h_pqc, seed=11)
    assert step.spike_bits.shape == (2,)
    assert 0.0 <= step.spike_probability <= 1.0
    assert step.rho_mem_next.shape == (2, 2)
    assert abs(np.trace(step.rho_mem_next) - 1.0) < 1e-10
    assert 0.5 - 1e-9 <= step.memory_purity <= 1.0 + 1e-9


def test_bures_flow_quantum_diffusion_and_qntk() -> None:
    """Bures-Wasserstein geodesic, weak-measurement diffusion, and QSP-QNTK/dQNTK satisfy exact
    invariants.
    """
    rho0 = np.diag([0.8, 0.2]).astype(np.complex128)
    psi1 = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho1 = 0.85 * np.outer(psi1, psi1.conj()) + 0.15 * np.eye(2, dtype=np.complex128) / 2.0
    geo = qai.bures_wasserstein_geodesic(rho0, rho1, t=0.5)
    assert geo.trace_error < 1e-12
    assert geo.min_eigenvalue >= -1e-12
    assert geo.bures_velocity_norm > 0.0
    assert geo.bures_distance_endpoints > 0.0

    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho_bell = np.outer(bell, bell.conj())
    diff_res = qai.quantum_diffusion_forward_lindblad(rho_bell, t=5.0, gamma=2.0)
    assert diff_res.trace_error < 1e-12
    assert diff_res.trace_dist_to_mixed < 0.05

    x = np.linspace(0.1, 0.9, 5)
    K_qsp = qai.qsp_analytic_qntk(x, x, depth=12, n_params=13)
    assert K_qsp.shape == (5, 5)
    assert np.allclose(K_qsp, K_qsp.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(K_qsp))) >= -1e-10

    rng = np.random.default_rng(5)
    J = rng.normal(size=(4, 6))
    H = rng.normal(size=(4, 6, 6))
    H = 0.5 * (H + np.swapaxes(H, 1, 2))
    eps = np.array([0.4, -0.3, 0.2, -0.1])
    spec = qai.analyze_qntk_and_dqntk(J, H, eps, eta=0.05)
    assert spec.eta_crit > 0.0
    assert spec.condition_number >= 1.0
    assert spec.dqntk_correction_norm > 0.0


def test_fibonacci_anyon_algebra_and_honeycomb_floquet_code() -> None:
    """Fibonacci anyon Pentagon/Hexagon/Yang-Baxter hold to 1e-14; Honeycomb Floquet code closes at
    period 6.
    """
    fib = qai.verify_fibonacci_pentagon_hexagon()
    assert fib.f_unitarity_err < 1e-14
    assert fib.f_involution_err < 1e-14
    assert fib.pentagon_max_err < 1e-14
    assert fib.hexagon_plus_max_err < 1e-14
    assert fib.hexagon_minus_max_err < 1e-14
    assert fib.yang_baxter_err < 1e-14
    assert fib.torsion_order10_err < 1e-14

    code = qai.HoneycombFloquetCode(lx=3, ly=3)
    cyc = code.verify_full_cycle()
    assert cyc.n_qubits == 18
    assert cyc.k_logical == 2
    assert cyc.isg_ranks == (16, 16, 16)
    assert cyc.all_plaquettes_commute_with_checks is True
    assert cyc.symplectic_gram_preserved is True
    assert cyc.period3_automorphism_nontrivial is True
    assert cyc.period6_closure_exact is True
    assert cyc.single_error_plaquette_weight == 2


def test_process_tensor_comb_and_kerr_cat_noise_bias() -> None:
    """2-step Process Tensor satisfies causality hierarchy & PPT negativity; Kerr-Cat shows
    exponential bias.
    """
    from scipy.linalg import expm

    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    h_heis = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    u_heis = expm(-1j * (np.pi / 4.0) * h_heis)
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    rho_se = np.outer(psi0, psi0.conj())

    T2 = qai.build_process_tensor_choi(rho_se, [u_heis, u_heis], d_s=2, d_e=2)
    caus = qai.verify_comb_causality(T2, k_steps=2, d_s=2)
    assert caus.hermitian_err < 1e-12
    assert caus.min_eigenvalue >= -1e-12
    assert caus.max_hierarchy_err < 1e-12
    assert caus.base_trace_err < 1e-12
    assert abs(caus.total_trace - 4.0) < 1e-12

    mem = qai.process_tensor_memory_metrics(T2, k_steps=2, d_s=2, cut_k=1)
    assert mem.operator_schmidt_rank > 1
    assert mem.ppt_negativity > 0.1
    assert mem.choi_qmi_bits > 0.5

    kc = qai.kerr_cat_spectrum(n_fock=36, kerr_k=1.0, alpha=2.2)
    assert kc.parity_commutator_err < 1e-12
    assert kc.degeneracy_splitting < 1e-9
    assert kc.fidelity_even_cat > 1.0 - 1e-9
    assert kc.fidelity_odd_cat > 1.0 - 1e-9

    b1 = qai.kerr_cat_liouvillian_rates(
        n_fock=22, kerr_k=1.0, alpha=1.3, kappa1=0.02, kappa2=0.2, n_th=0.05
    )
    b2 = qai.kerr_cat_liouvillian_rates(
        n_fock=22, kerr_k=1.0, alpha=1.8, kappa1=0.02, kappa2=0.2, n_th=0.05
    )
    assert b2.noise_bias > b1.noise_bias * 2.0
    assert b2.gamma_x < b1.gamma_x


def test_discocirc_language_and_multilingual_disambiguation() -> None:
    """DisCoCirc induces entity entanglement & coreference; CN/EN polysemes collapse to aligned
    sense.
    """
    from scipy.linalg import expm

    rho_dog = np.diag([0.9, 0.1]).astype(np.complex128)
    rho_vase = np.diag([0.85, 0.15]).astype(np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    u_broke = expm(-1j * 0.65 * (np.kron(sx, sx) + 0.4 * np.kron(sz, sz)))
    disc = qai.compose_discocirc_discourse(
        [rho_dog, rho_vase], [([0, 1], [u_broke])], qmi_pair=(0, 1)
    )
    assert disc.trace_error < 1e-12
    assert disc.entity_qmi_bits > 0.05

    u_clumsy = expm(-1j * 0.8 * sx)
    rho_coref = qai.coreference_bind(disc.rho_discourse, [u_clumsy], [0, 1], [0.75, 0.25], [2, 2])
    assert qai.von_neumann_entropy_bits(rho_coref) > disc.discourse_entropy_bits

    # Multilingual EN "bank" vs ZH "行" in financial context
    rho_bank = qai.build_polysemous_state([0.45, 0.40, 0.15], coherence=0.25)
    rho_hang = qai.build_polysemous_state([0.35, 0.45, 0.20], coherence=0.20)
    res_en = qai.povm_disambiguate(rho_bank, [0.96, 0.03, 0.01], target_sense_idx=0)
    res_zh = qai.povm_disambiguate(rho_hang, [0.97, 0.015, 0.015], target_sense_idx=0)
    assert res_en.entropy_drop_bits > 1.0 and res_en.target_fidelity > 0.95
    assert res_zh.entropy_drop_bits > 1.0 and res_zh.target_fidelity > 0.95
    assert qai.uhlmann_fidelity_states(res_en.rho_collapsed, res_zh.rho_collapsed) > 0.99


def test_knowledge_graph_bvn_logic_and_sheaf_interference_rag() -> None:
    """Kraus KGE multi-hop inference, BvN logic, sheaf consistency, and Grover interference
    retrieval.
    """
    d = 4
    rng = np.random.default_rng(13)
    A = rng.normal(size=(2 * d, 2 * d)) + 1j * rng.normal(size=(2 * d, 2 * d))
    k_ops = qai.cayley_kraus_channel(A, d=d, kappa=2)
    assert np.linalg.norm(sum(K.conj().T @ K for K in k_ops) - np.eye(d)) < 1e-12

    entities = [np.outer(np.eye(d)[i], np.eye(d)[i]) for i in range(d)]
    # Deterministic 2-hop permutation channel: 0 -> 1 -> 2
    P_shift = np.roll(np.eye(d, dtype=np.complex128), 1, axis=0)
    kg_res = qai.kg_multihop_infer(entities[0], [[P_shift], [P_shift]], entities)
    assert kg_res.top_entity_idx == 2
    assert kg_res.trace_error < 1e-12

    P_A = entities[0] + entities[1]
    P_B = entities[1] + entities[2]
    assert np.linalg.norm(P_A @ qai.bvn_not(P_A)) < 1e-12
    assert np.linalg.norm(qai.bvn_and(P_A, P_B) - entities[1]) < 1e-12
    assert np.linalg.norm(qai.bvn_or(P_A, P_B) - (entities[0] + entities[1] + entities[2])) < 1e-12

    # Sheaf energy: consistent vs contradictory
    x_cons = {0: np.array([1.0, 0.0]), 1: np.array([1.0, 0.0])}
    x_bad = {0: np.array([1.0, 0.0]), 1: np.array([-1.0, 0.0])}
    eye2 = np.eye(2)
    assert qai.sheaf_coboundary_energy(x_cons, [(0, 1)], [(eye2, eye2)]) < 1e-12
    assert qai.sheaf_coboundary_energy(x_bad, [(0, 1)], [(eye2, eye2)]) > 3.5

    rag = qai.quantum_interference_retrieve(n_candidates=64, consistent_indices=[7, 42])
    assert rag.consistent_prob_quantum > 0.99
    assert rag.interference_gain > 30.0


def test_cross_domain_alignment_and_few_shot_pgm_transfer() -> None:
    """Unitary & Kraus adapters reduce Bures/QMMD >90% and lift 3-shot transfer accuracy
    dramatically.
    """
    from scipy.linalg import polar

    rng = np.random.default_rng(21)
    d, c_num = 8, 4
    base_vecs = np.eye(d, dtype=np.complex128)[:c_num]
    src_protos = [0.9 * np.outer(v, v.conj()) + 0.1 * np.eye(d) / d for v in base_vecs]

    raw = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    U_true, _ = polar(raw)
    tgt_protos = [
        0.85 * (U_true @ rs @ U_true.conj().T) + 0.15 * np.eye(d) / d for rs in src_protos
    ]

    src_ens = np.array([src_protos[i % c_num] for i in range(40)])
    tgt_ens = np.array([tgt_protos[i % c_num] for i in range(40)])
    y_test = np.array([i % c_num for i in range(40)])

    U_hat, rep_u = qai.fit_unitary_domain_adapter(
        src_ens,
        tgt_ens,
        src_protos=src_protos,
        tgt_protos=tgt_protos,
        steps=80,
        lam_mmd=0.3,
        gamma=1.5,
        lr=0.3,
    )
    assert rep_u.manifold_constraint_err < 1e-12
    assert rep_u.bw_reduction_ratio > 0.85
    assert rep_u.qmmd_reduction_ratio > 0.85

    k_ops, rep_k = qai.fit_kraus_domain_adapter(
        src_ens, tgt_ens, src_protos, tgt_protos, U_hat, rank=2, steps=80, lr=0.15, gamma=1.5
    )
    assert rep_k.manifold_constraint_err < 1e-12
    assert rep_k.bw_reduction_ratio > 0.90

    povm_raw = qai.pretty_good_measurement_povm(src_protos)
    acc_raw = float(np.mean(qai.classify_with_povm(povm_raw, tgt_ens) == y_test))
    aligned_protos = [U_hat @ rs @ U_hat.conj().T for rs in src_protos]
    povm_aligned = qai.pretty_good_measurement_povm(aligned_protos)
    acc_aligned = float(np.mean(qai.classify_with_povm(povm_aligned, tgt_ens) == y_test))
    assert acc_aligned >= 0.95
    assert acc_aligned > acc_raw + 0.30

    # Barnum-Knill binary bound
    psi_a = np.array([1.0, 0.0], dtype=np.complex128)
    psi_b = np.array([np.cos(0.4), np.sin(0.4)], dtype=np.complex128)
    ra, rb = np.outer(psi_a, psi_a.conj()), np.outer(psi_b, psi_b.conj())
    _, p_hel = qai.helstrom_optimal_povm(ra, rb, pi0=0.5, pi1=0.5)
    pgm2 = qai.pretty_good_measurement_povm([ra, rb])
    p_pgm = 0.5 * float(np.real(np.trace(pgm2[0] @ ra) + np.trace(pgm2[1] @ rb)))
    assert p_hel**2 - 1e-9 <= p_pgm <= p_hel + 1e-9


def test_quantum_logic_modus_ponens_and_ksat_interference() -> None:
    """Non-commuting Quantum Modus Ponens is exact; Grover & ITE solve 6-var 3-SAT with >99%
    prob.
    """
    v0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    v1 = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    v_mix = np.array([0.0, np.cos(0.5), np.sin(0.5)], dtype=np.complex128)
    P = np.outer(v0, v0.conj()) + np.outer(v1, v1.conj())
    Q = np.outer(v0, v0.conj()) + np.outer(v_mix, v_mix.conj())

    psi_prior = np.array([0.2, 0.7, np.sqrt(1.0 - 0.04 - 0.49)], dtype=np.complex128)
    rho_prior = np.outer(psi_prior, psi_prior.conj())
    mp = qai.verify_quantum_modus_ponens(rho_prior, P, Q)
    assert mp.commutator_norm > 0.5
    assert abs(mp.entailment_prob_p_then_imp - 1.0) < 1e-12
    assert abs(mp.entailment_prob_imp_then_p - 1.0) < 1e-12
    assert mp.order_effect_prob_gap > 0.1

    # Contradiction detection
    u_p = qai.luders_belief_update(rho_prior, P)
    assert u_p.rho_post is not None
    u_contra = qai.luders_belief_update(u_p.rho_post, np.eye(3) - P)
    assert u_contra.is_contradiction is True

    # 6-variable 3-SAT with unique solution 43 = 101011
    clauses = [
        (1, 2, 3),
        (1, 2, -3),
        (1, -2, 3),
        (1, -2, -3),
        (-2, 3, 4),
        (-2, 3, -4),
        (-2, -3, 4),
        (-2, -3, -4),
        (3, 4, 5),
        (3, 4, -5),
        (3, -4, 5),
        (3, -4, -5),
        (-4, 5, 6),
        (-4, 5, -6),
        (-4, -5, 6),
        (-4, -5, -6),
        (5, 1, 2),
        (5, 1, -2),
        (5, -1, 2),
        (5, -1, -2),
        (6, 1, 2),
        (6, 1, -2),
        (6, -1, 2),
        (6, -1, -2),
    ]
    sat_g = qai.grover_ksat_solver(6, clauses)
    sat_i = qai.ite_ksat_solver(6, clauses, tau=4.0)
    assert sat_g.is_satisfiable and sat_g.satisfaction_probability > 0.95
    assert sat_i.is_satisfiable and sat_i.satisfaction_probability > 0.95
    assert sat_g.best_assignment_int == 43

    unsat = qai.grover_ksat_solver(2, [(1, 2), (1, -2), (-1, 2), (-1, -2)])
    assert unsat.is_satisfiable is False and unsat.min_energy >= 1.0


def test_autonomous_qfim_ewc_ogp_and_holevo_explorer() -> None:
    """Proximal QFIM-EWC+OGP retains Task A >95% while learning Task B; Holevo picks informative
    probes.
    """

    def _ry(a: float) -> np.ndarray:
        return np.array(
            [[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=np.complex128
        )

    def _rz(a: float) -> np.ndarray:
        return np.array([[np.exp(-0.5j * a), 0.0], [0.0, np.exp(0.5j * a)]], dtype=np.complex128)

    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)

    def _circuit(theta: np.ndarray) -> np.ndarray:
        U = np.eye(4, dtype=np.complex128)
        for layer in range(4):
            t0, t1, t2, t3 = theta[4 * layer : 4 * layer + 4]
            U = np.kron(_rz(t1) @ _ry(t0), _rz(t3) @ _ry(t2)) @ U
            U = (cnot if layer % 2 == 0 else cz) @ U
        return U

    def _state_and_jac(theta: np.ndarray, psi_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi = _circuit(theta) @ psi_in
        eps = 1e-6
        jac = np.zeros((4, len(theta)), dtype=np.complex128)
        for i in range(len(theta)):
            tp = theta.copy()
            tp[i] += eps
            tm = theta.copy()
            tm[i] -= eps
            jac[:, i] = (_circuit(tp) @ psi_in - _circuit(tm) @ psi_in) / (2.0 * eps)
        return psi, jac

    phi_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    tgt_a = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    phi_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    tgt_b = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)

    rng = np.random.default_rng(7)
    theta = rng.uniform(-0.5, 0.5, size=16)
    for _ in range(120):
        psi, jac = _state_and_jac(theta, phi_a)
        ov = np.vdot(tgt_a, psi)
        grad = -2.0 * np.real(np.conj(ov) * (tgt_a.conj() @ jac))
        theta -= 0.25 * grad
    theta_a = theta.copy()
    f_a_init = abs(np.vdot(tgt_a, _circuit(theta_a) @ phi_a)) ** 2
    assert f_a_init > 0.99

    F_A = qai.qfim_pure_state(theta_a, _state_and_jac, phi_a)
    sub = qai.build_qfim_subspace(F_A, rel_tol=1e-3)
    assert sub.stiff_rank == 6  # exact 2*(d-1) for d=4

    theta_cl = theta_a.copy()
    for _ in range(160):
        psi, jac = _state_and_jac(theta_cl, phi_b)
        ov = np.vdot(tgt_b, psi)
        grad_b = -2.0 * np.real(np.conj(ov) * (tgt_b.conj() @ jac))
        theta_cl = qai.qewc_ogp_step(theta_cl, grad_b, theta_a, sub, eta=0.2, lam=2.5)

    f_a_after = abs(np.vdot(tgt_a, _circuit(theta_cl) @ phi_a)) ** 2
    f_b_after = abs(np.vdot(tgt_b, _circuit(theta_cl) @ phi_b)) ** 2
    assert f_a_after > 0.95
    assert f_b_after > 0.95

    # Holevo epistemic explorer selects equatorial probe over polar eigenstate of RZ
    pool = [
        np.array([1.0, 0.0], dtype=np.complex128),  # polar (insensitive to RZ)
        np.array([1.0, 1.0], dtype=np.complex128)
        / np.sqrt(2.0),  # equatorial (maximally informative)
    ]
    ensemble_u = [_rz(a) for a in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)]
    weights = np.full(16, 1.0 / 16.0)
    q_res = qai.select_epistemic_query(pool, [0, 1], weights, ensemble_u, noise_p=0.05)
    assert q_res.selected_index == 1
    assert 0.0 < q_res.holevo_info_gain_bits <= 1.0


def test_quantum_state_packet_lazy_cache_and_spherical_bures() -> None:
    """Lazy spectral cache avoids eigh on unitary/QSP fast paths; Spherical Bures keeps exact
    Tr=1.
    """
    from scipy.linalg import polar

    rng = np.random.default_rng(901)
    d = 8
    pkt = qai.encode_unicode_to_packet("春江花月夜", dim=d)
    pkt.ensure_spectral()
    assert pkt.eigh_calls == 1

    # Chain 3 unitaries + 2 spectral QSP filters -> ZERO additional eigh calls!
    for _ in range(3):
        V, _ = polar(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
        pkt.apply_unitary(V)
    qai.spectral_qsp_activate(pkt, sharpness=2.0)
    qai.spectral_qsp_activate(pkt, sharpness=1.5)
    assert pkt.eigh_calls == 1
    assert pkt.fast_path_ops == 5

    tr_err, herm_err, min_eig = pkt.verify_invariants()
    assert tr_err < 1e-12
    assert herm_err < 1e-12
    assert min_eig >= pkt.eta / d - 1e-15

    # Exact unit-trace Spherical Bures geodesic at t=0.5 (unlike cone geodesic)
    pkt2 = qai.encode_unicode_to_packet("Morning light over water", dim=d)
    bures = qai.spherical_bures_geodesic(pkt, pkt2, t=0.5)
    assert bures.trace_error < 1e-12
    assert 0.0 <= bures.fidelity <= 1.0
    assert bures.theta >= 0.0


def test_fused_stiefel_kraus_compression_and_petz_self_heal() -> None:
    """Multi-hop Kraus fusion compresses rank <= d with <1e-13 completeness error; Petz lifts
    fidelity.
    """
    d = 6
    eye = np.eye(d, dtype=np.complex128)
    shift = np.roll(eye, 1, axis=0)
    phase = np.diag([(-1.0) ** i for i in range(d)]).astype(np.complex128)
    k_hop1 = [np.sqrt(0.85) * eye, np.sqrt(0.075) * shift, np.sqrt(0.075) * phase]
    k_hop2 = [np.sqrt(0.80) * eye, np.sqrt(0.10) * shift, np.sqrt(0.10) * phase]

    comp = qai.fused_kraus_compress_stiefel(k_hop1, k_hop2, max_rank=d)
    assert comp.input_rank == 9
    assert comp.compressed_rank <= d
    assert comp.completeness_error < 1e-13

    # Petz self-healing recovers fidelity under 25% noise
    ref_pkt = qai.QuantumStatePacket(
        rho=0.92 * np.outer(eye[0], eye[0].conj()) + 0.08 * eye / d, dirty=True
    )
    noise_ch = [np.sqrt(0.75) * eye, np.sqrt(0.125) * shift, np.sqrt(0.125) * phase]
    noisy_pkt = ref_pkt.clone().apply_kraus(noise_ch)
    heal = qai.petz_self_heal(noisy_pkt, noise_ch, ref_pkt)
    assert heal.fidelity_after > heal.fidelity_before + 0.05
    assert heal.fidelity_after > 0.90


def test_unified_fused_quantum_brain_end_to_end_and_ablation() -> None:
    """UnifiedFusedQuantumBrain fuses all 5 stages and strictly outperforms ablated baselines."""
    from scipy.linalg import polar

    rng = np.random.default_rng(909)
    d, c_num = 8, 4
    eye = np.eye(d, dtype=np.complex128)
    src_protos = [0.92 * np.outer(eye[c], eye[c].conj()) + 0.08 * eye / d for c in range(c_num)]
    U_shift, _ = polar(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    tgt_protos = [0.88 * (U_shift @ rs @ U_shift.conj().T) + 0.12 * eye / d for rs in src_protos]
    src_ens = np.array([src_protos[i % c_num] for i in range(32)])
    tgt_ens = np.array([tgt_protos[i % c_num] for i in range(32)])
    y_test = np.array([i % c_num for i in range(32)])

    # Full vs Abl-1 (no domain adapter)
    brain_full = qai.UnifiedFusedQuantumBrain(dim=d, n_classes=c_num)
    brain_full.class_prototypes = [qai.QuantumStatePacket(rho=rs, dirty=True) for rs in src_protos]
    brain_full._rebuild_pgm()
    bw_drop = brain_full.fit_domain_adapter(
        src_ens, tgt_ens, src_protos, tgt_protos, steps=60, lam_mmd=0.3, gamma=1.5, lr=0.3
    )
    assert bw_drop > 0.85

    v0, v1 = eye[0], eye[1]
    v_mix = np.zeros(d, dtype=np.complex128)
    v_mix[1], v_mix[2] = np.cos(0.45), np.sin(0.45)
    brain_full.set_logic_rule(
        np.outer(v0, v0.conj()) + np.outer(v1, v1.conj()),
        np.outer(v0, v0.conj()) + np.outer(v_mix, v_mix.conj()),
    )

    preds_full = []
    for rho_t in tgt_ens[:16]:
        res = brain_full.infer_packet(
            qai.QuantumStatePacket(rho=rho_t, dirty=True), geodesic_t=0.25
        )
        preds_full.append(res.predicted_class)
        assert res.trace_error < 1e-11
        assert res.hermiticity_error < 1e-11
        assert res.eigh_calls == 1
    acc_full = float(np.mean(np.array(preds_full) == y_test[:16]))
    assert acc_full >= 0.95

    brain_abl1 = qai.UnifiedFusedQuantumBrain(dim=d, n_classes=c_num, use_domain_adapter=False)
    brain_abl1.class_prototypes = [qai.QuantumStatePacket(rho=rs, dirty=True) for rs in src_protos]
    brain_abl1._rebuild_pgm()
    preds_abl1 = [
        brain_abl1.infer_packet(
            qai.QuantumStatePacket(rho=rho_t, dirty=True), geodesic_t=0.25
        ).predicted_class
        for rho_t in tgt_ens[:16]
    ]
    acc_abl1 = float(np.mean(np.array(preds_abl1) == y_test[:16]))
    assert acc_full > acc_abl1 + 0.30

    # Continual retention: QFIM-protected vs Abl-5 unprotected overwrite
    U_b, _ = polar(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    task_b_protos = [U_b @ tp @ U_b.conj().T for tp in tgt_protos]
    retain_full = brain_full.consolidate_continual_memory(task_b_protos, blend_alpha=0.65)
    assert retain_full >= 0.95

    brain_abl5 = qai.UnifiedFusedQuantumBrain(dim=d, n_classes=c_num, use_qfim_continual=False)
    brain_abl5.class_prototypes = [qai.QuantumStatePacket(rho=tp, dirty=True) for tp in tgt_protos]
    brain_abl5._rebuild_pgm()
    retain_abl5 = brain_abl5.consolidate_continual_memory(task_b_protos, blend_alpha=0.65)
    assert retain_full > retain_abl5 + 0.30

    # Holevo autonomous epistemic probe selection
    p_info = [np.outer(eye[0], eye[0].conj()), np.outer(eye[1], eye[1].conj())]
    p_flat = [eye / d, eye / d]
    best_idx, best_gain = brain_full.select_epistemic_probe([p_flat, p_info])
    assert best_idx == 1 and best_gain > 0.9


def test_pragmatic_blending_and_noncommuting_scope() -> None:
    """Conceptual blending produces emergent metaphor mass; pragmatic comb detects irony; scope
    parser is non-commuting.
    """
    rng = np.random.default_rng(1001)
    d = 4
    g1 = np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128)
    g2 = np.roll(np.eye(d, dtype=np.complex128), 1, axis=0)
    g2 = 0.5 * (g2 + g2.conj().T)
    w_raw = rng.standard_normal((d * d, d * d)) + 1j * rng.standard_normal((d * d, d * d))
    w_u, _ = np.linalg.qr(w_raw)
    blender = qai.QuantumConceptualBlender(d, [(1.2, g1, g2)], w_u, swap_coupling=0.25)
    res = blender.blend(np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0]), tau=0.9)
    assert res.emerge_entropy_bits > 0.2
    assert res.emergent_mass > 0.1
    assert abs(np.trace(res.rho_blend).real - 1.0) < 1e-10

    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    comb = qai.NonMarkovianPragmaticComb(
        2, 2, 0.0 * z, 0.0 * z, [(x, x), (y, y), (z, z)], g_prag=0.5, dt=np.pi / 2.0
    )
    rho0 = np.kron(np.diag([1.0, 0.0]), np.diag([1.0, 0.0])).astype(np.complex128)
    hist_sincere = [[np.eye(2, dtype=np.complex128)]]
    hist_ironic = [[x]]
    rep = comb.causal_break_probe(
        rho0,
        [hist_sincere, hist_ironic],
        np.array([1.0, 0.0]),
        [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])],
    )
    assert rep.irony_trace_distance > 0.1
    assert rep.non_markovianity > 1e-4

    p_a = np.diag([1.0, 1.0, 0.0, 0.0]).astype(np.complex128)
    v_b = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.complex128) / np.sqrt(
        2.0
    )
    p_b = v_b @ v_b.conj().T
    parser = qai.NonCommutingScopeParser(p_a, p_b)
    s_res = parser.parse(
        np.array([1.0, 1.0, 0.5, 0.0]),
        p_a,
        control_amplitudes=(1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)),
    )
    assert s_res.commutator_norm > 0.5
    assert abs(s_res.prob_order_ab + s_res.prob_order_ba - 1.0) < 1e-12


def test_loopy_qbp_hyperbolic_mera_and_quantum_do_calculus() -> None:
    """QBP matches exact marginals; Hyperbolic MERA has unit bulk recovery & monotonic QMI; ICO
    beats separable.
    """
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    qbp = qai.run_loopy_quantum_bp(
        4,
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [0.4 * z + 0.2 * x for _ in range(4)],
        [0.25 * np.kron(z, z) + 0.15 * np.kron(x, x) for _ in range(4)],
        beta=0.4,
        damping=0.5,
    )
    assert qbp.max_marginal_trace_error < 1e-2

    mera = qai.HolographicHyperbolicMERA(
        swaps=(0.22, 0.18), isometries=((0.72, 0.68), (0.75, 0.70), (0.78, 0.73))
    ).evaluate_hierarchy(np.array([1.0, 1j]))
    assert mera.isometry_error < 1e-13
    assert abs(mera.bulk_recovery_fidelity - 1.0) < 1e-12
    qmi = mera.mean_qmi_by_geodesic_dist
    assert qmi[2] > qmi[4] > qmi[6]

    causal = qai.evaluate_quantum_do_calculus_and_ico(confounder_visibility=0.85)
    assert causal.do_intervention_gap > 0.20
    assert causal.quantum_ace > 0.20
    assert abs(causal.ico_witness_quantum_switch - 1.0) < 1e-12
    assert abs(causal.ico_witness_separable - 0.5) < 1e-12


def test_zero_shot_barycenter_qirm_and_su2_commutant() -> None:
    """BW barycenter converges <1e-10; SU(2)^3 commutant has dim 5 and zero-shot shift drift
    <1e-14.
    """
    from scipy.linalg import expm

    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    protos = []
    for ang in (-0.5, -0.15, 0.2, 0.55):
        u_s = expm(-1j * ang * np.kron(z, x))
        base = np.diag([0.65, 0.15, 0.12, 0.08]).astype(np.complex128)
        protos.append(u_s @ base @ u_s.conj().T)
    bary = qai.bures_wasserstein_barycenter(protos, tol=1e-12)
    assert bary.fixed_point_residual < 1e-10

    comm = qai.build_su2_commutant_basis(3)
    assert len(comm) == 5
    e0_raw = np.diag([0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1]).astype(np.complex128)
    twirled = qai.twirl_equivariant_povm([e0_raw, np.eye(8) - e0_raw], comm)
    assert np.linalg.norm(twirled[0] + twirled[1] - np.eye(8)) < 1e-13
    u_g = expm(-1j * 0.73 * (0.5 * x + 0.3 * y - 0.4 * z))
    ug3 = np.kron(np.kron(u_g, u_g), u_g)
    rho3 = np.diag([0.4, 0.2, 0.15, 0.1, 0.05, 0.05, 0.03, 0.02]).astype(np.complex128)
    drift = abs(float(np.real(np.trace(twirled[0] @ (ug3 @ rho3 @ ug3.conj().T - rho3)))))
    assert drift < 1e-14


def test_quantum_agm_first_order_logic_and_abduction() -> None:
    """AGM resolves contradictions preserving high-entrenchment qubits; ∀/∃ obey De Morgan;
    Abduction picks simple state.
    """
    ket000 = np.zeros(8, dtype=np.complex128)
    ket000[0] = 1.0
    rho_prior = np.outer(ket000, ket000.conj())
    pi_q0_1 = np.kron(np.diag([0.0, 1.0]), np.eye(4, dtype=np.complex128))
    agm = qai.quantum_agm_revise(rho_prior, pi_q0_1, 3, [1.0, 2.0, 3.0])
    assert agm.was_contradictory is True
    assert abs(agm.success_trace - 1.0) < 1e-12
    assert agm.min_eigenvalue >= -1e-12

    p0_fo = np.diag([1.0, 1.0, 0.0, 0.0]).astype(np.complex128)
    v_b = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.complex128) / np.sqrt(
        2.0
    )
    p1_fo = v_b @ v_b.conj().T
    dm_err = float(
        np.linalg.norm(
            (np.eye(4) - qai.quantum_forall_projector([p0_fo, p1_fo]))
            - qai.quantum_exists_projector([np.eye(4) - p0_fo, np.eye(4) - p1_fo]),
            "fro",
        )
    )
    assert dm_err < 1e-13

    pi_even = np.diag([1.0, 0.0, 0.0, 1.0]).astype(np.complex128)
    abd = qai.quantum_abductive_synthesis(
        [np.eye(4, dtype=np.complex128)],
        pi_even,
        2,
        steps=250,
        seed=100,
        restarts=2,
        beta_lik=10.0,
        lambda_s=0.35,
        lambda_p=0.45,
        lr=0.15,
        delta=1e-08,
    )
    assert abd.likelihood > 0.99
    assert abd.avg_pauli_weight < 1.6


def test_empowerment_bures_dreaming_and_ewl_self_play() -> None:
    """Empowerment prefers coherent hubs over noise traps; Bures dreaming keeps Tr=1; EWL beats
    classical Nash.
    """
    i2 = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    k_clean = [np.sqrt(0.95) * i2, np.sqrt(0.05) * z]
    k_trap = [
        np.sqrt(0.08) * i2,
        np.sqrt(0.92 / 3) * x,
        np.sqrt(0.92 / 3) * y,
        np.sqrt(0.92 / 3) * z,
    ]
    emp_clean = qai.riemannian_quantum_empowerment(
        k_clean, n_iters=20, k_actions=4, alpha=0.5, lr_u=0.25, lr_p=0.5
    )
    emp_trap = qai.riemannian_quantum_empowerment(
        k_trap, n_iters=20, k_actions=4, alpha=0.5, lr_u=0.25, lr_p=0.5
    )
    assert emp_clean.empowerment_bits > emp_trap.empowerment_bits + 0.8

    dreams = qai.bures_dreaming_synthesize(
        np.diag([0.7, 0.2, 0.07, 0.03]).astype(np.complex128), n_dreams=4
    )
    assert len(dreams) == 4
    for d_pkt in dreams:
        tr_e, herm_e, _ = d_pkt.verify_invariants()
        assert tr_e < 1e-12 and herm_e < 1e-12

    ewl = qai.ewl_quantum_self_play(n_steps=80, lr=0.15)
    assert ewl.quantum_nash_payoff[0] > 2.95
    assert ewl.classical_nash_payoff[0] < 1.05
    assert ewl.max_unilateral_deviation < 1e-3
    assert ewl.pruned_gate_count == 1


def test_quantum_iit_global_workspace_vbqai_and_qdp() -> None:
    """GHZ3 has Phi_Q=2b; QGW raises Phi_Q from 0; VBQAI detects drift >0.9999; QDP saturates
    hockey-stick.
    """
    from scipy.linalg import expm

    prod = np.zeros(8, dtype=np.complex128)
    prod[0] = 1.0
    assert qai.pure_state_bures_phi_fast(prod, 3) < 1e-12

    ghz3 = np.zeros(8, dtype=np.complex128)
    ghz3[0] = ghz3[7] = 1.0 / np.sqrt(2.0)
    iit = qai.quantum_iit_phi(np.outer(ghz3, ghz3.conj()), 3)
    assert abs(iit.phi_qmi_bits - 2.0) < 1e-10
    assert abs(iit.phi_bures - 1.0) < 1e-10

    sal_obs = np.diag([0.0, 1.0]).astype(np.complex128)
    ket_init = np.kron(np.array([1.0, 0.0]), np.kron(np.array([0.0, 1.0]), np.array([0.6, 0.8])))
    rho_ign, _ = qai.quantum_global_workspace_ignition(
        np.outer(ket_init, ket_init.conj()), sal_obs, n_modules=2, zz_coupling=0.6
    )
    assert qai.quantum_iit_phi(rho_ign, 3).phi_qmi_bits > 0.5

    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    v_adv = expm(-1j * 0.35 * (0.6 * z + 0.8 * y))
    vbqai = qai.clifford_twirl_verify_inference([v_adv], soundness_alpha=1e-4)
    assert vbqai.total_detect_prob >= 1.0 - 1e-4

    qdp = qai.calibrate_qdp_depolarizing(eps=0.5, delta=0.01, d=4, bures_radius_w=0.3)
    assert abs(qdp.worst_case_hockey_stick - 0.01) < 1e-10


def test_nystrom_compression_and_apex_cognitive_core() -> None:
    """Nystrom compression certifies Tr=1, PSD, F >= 1 - Delta_tr; ApexQuantumCognitiveCore runs
    end-to-end.
    """
    rng = np.random.default_rng(1010)
    u_r, _ = np.linalg.qr(rng.standard_normal((64, 6)) + 1j * rng.standard_normal((64, 6)))
    w_r = np.array([0.45, 0.25, 0.15, 0.08, 0.05, 0.02])
    rho64 = (u_r * w_r) @ u_r.conj().T
    nyst = qai.compress_density_nystrom(rho64, max_rank=10, trace_tol=1e-4)
    assert nyst.rank <= 6
    assert nyst.fidelity_lower_bound > 0.9999
    dense = nyst.to_dense()
    assert abs(np.trace(dense).real - 1.0) < 1e-12
    assert np.min(np.linalg.eigvalsh(dense)) >= -1e-12

    brain = qai.UnifiedFusedQuantumBrain(dim=8, n_classes=4)
    apex = qai.ApexQuantumCognitiveCore(
        brain,
        compression_threshold_dim=8,
        max_rank=4,
        qdp_eps=1.0,
        qdp_delta=0.01,
        qdp_bures_radius=0.3,
    )
    pkt = qai.encode_unicode_to_packet("星空与远山", dim=8)
    out = apex.infer(pkt, geodesic_t=0.25)
    assert 0 <= out.base_inference.predicted_class < 4
    assert out.qdp_optimal_p is not None and out.qdp_optimal_p >= 0.0
    assert out.base_inference.trace_error < 1e-11


def test_topological_semantic_braiding_ybe_and_jones() -> None:
    """Fibonacci braiding satisfies Artin R-III, unitary spectral YBE, exact Jones invariants, and
    charge protection.
    """
    space = qai.FibonacciFusionSpace(4)
    assert space.dim == 5
    s1, s2 = space.braid_generator(1), space.braid_generator(2)
    assert np.linalg.norm(s1 @ s2 @ s1 - s2 @ s1 @ s2, ord="fro") < 1e-13
    r1 = space.yang_baxter_gate(1, 0.6)
    r2 = space.yang_baxter_gate(2, 1.0)
    r3 = space.yang_baxter_gate(1, 0.4)
    rhs = (
        space.yang_baxter_gate(2, 0.4)
        @ space.yang_baxter_gate(1, 1.0)
        @ space.yang_baxter_gate(2, 0.6)
    )
    assert np.linalg.norm(r1 @ r2 @ r3 - rhs, ord="fro") < 1e-13
    assert np.linalg.norm(r1 @ r1.conj().T - np.eye(5), ord="fro") < 1e-13
    p3 = qai.YangBaxterSemanticParser(3)
    fig8 = p3.jones_polynomial(
        [
            qai.BraidToken("a", 1, 1),
            qai.BraidToken("b", 2, -1),
            qai.BraidToken("c", 1, 1),
            qai.BraidToken("d", 2, -1),
        ]
    )
    assert abs(fig8 - (1.0 - np.sqrt(5.0))) < 1e-12


def test_floquet_time_crystal_memory_and_krylov_recall() -> None:
    """Floquet DTC locks subharmonic omega=pi/T with zero Krylov cross-talk and zero-Softmax Born
    recall.
    """
    dtc = qai.FloquetTimeCrystalMemory(
        qai.FloquetDTCConfig(
            num_sectors=3,
            spins_per_sector=3,
            pulse_detuning=0.05,
            period=1.0,
            j1_coupling=1.15,
            j2_coupling=0.35,
            stark_intra=0.65,
            stark_inter=4.0,
            leakage_strength=0.0,
        )
    )
    u0 = dtc.build_floquet_unitary(detuning=0.0, leakage=0.0)
    max_dev, _ = qai.verify_pi_pairing_spectrum(u0[:8, :8])
    assert max_dev < 1e-12
    spec = dtc.compute_subharmonic_spectrum(0, num_cycles=64)
    assert abs(spec.peak_frequency - np.pi) < 1e-6
    assert spec.sfpr_pi_over_T > 0.85
    iso = dtc.measure_krylov_isolation(num_cycles=32)
    assert iso["block_diagonality_error"] < 1e-14
    assert iso["max_leakage"] < 1e-14
    dtc.encode_turn(0, np.array([1.0, 0.0, 0.0, 0.0]))
    dtc.encode_turn(0, np.array([0.0, 1.0, 0.0, 0.0]))
    rec = dtc.resonant_recall(0, np.array([0.0, 1.0, 0.0, 0.0]), num_cycles=32)
    assert abs(float(np.sum(rec.born_probabilities)) - 1.0) < 1e-12
    assert int(rec.top_turn_indices[0]) == 1


def test_floquet_isolation_distinguishes_tiny_leakage_from_roundoff():
    dtc = qai.FloquetTimeCrystalMemory(
        qai.FloquetDTCConfig(
            num_sectors=2,
            spins_per_sector=1,
            leakage_strength=1e-9,
            period=1.0,
            j1_coupling=1.15,
            j2_coupling=0.35,
            stark_intra=0.65,
            stark_inter=4.0,
            pulse_detuning=0.05,
        )
    )
    isolated = dtc.build_floquet_unitary(leakage=0.0)
    assert dtc.measure_krylov_isolation(64, isolated)["max_leakage"] == 0
    tiny = pytest.approx(1e-18, rel=1e-6, abs=0)
    assert dtc.measure_krylov_isolation(2)["max_leakage"] == tiny
    dtc.encode_turn(1, np.array([1.0]))
    assert dtc.resonant_recall(1, np.array([1.0]), num_cycles=2).cross_talk_leakage == tiny


def test_holographic_bulk_cognition_wedge_and_modular_flow() -> None:
    """HaPPY [[5,1,3]] recovers bulk exactly from any 3-site wedge and obeys exact KMS modular
    flow.
    """
    code = qai.HolographicIsometryCode(_example_isometry(), local_dim=2)
    assert np.linalg.norm(code.isometry.conj().T @ code.isometry - np.eye(2), ord="fro") < 1e-13
    rho_bulk = np.array([[0.75, 0.2 - 0.1j], [0.2 + 0.1j, 0.25]], dtype=np.complex128)
    recon = qai.EntanglementWedgeReconstructor(code)
    rep = recon.evaluate_erasure_recovery(rho_bulk, (0, 2, 4), method="twirled_petz")
    assert rep.uhlmann_fidelity > 1.0 - 1e-10
    assert rep.relative_entropy_drop < 1e-11
    qes = qai.QuantumExtremalSurfaceAnalyzer(code).analyze_region(rho_bulk, (0, 2, 4))
    assert abs(qes.rt_gap) < 1e-10
    rho_a = code.boundary_erasure_channel(rho_bulk, (0, 2, 4))
    mod = qai.ModularFlowConceptExtractor(rho_a)
    op_x = np.diag(np.linspace(1.0, 2.0, 8)).astype(np.complex128)
    op_y = np.roll(np.eye(8, dtype=np.complex128), 1, axis=0)
    assert mod.verify_kms_identity(op_x, op_y) < 1e-11


def test_quantum_darwinism_sbs_consensus_and_hallucination_filter() -> None:
    """Ideal CNOT SBS achieves R_delta=N and consensus=1.0; uncoupled hallucinations are strictly
    rejected.
    """
    cfg = qai.DarwinismConfig(
        n_fragments=16,
        env_dim=2,
        monitoring_mode="apparatus",
        delta=0.05,
        lambda_discord=4.0,
        lambda_coherence=4.0,
        rejection_threshold=0.35,
    )
    cnot_th = np.column_stack([np.zeros(16), np.full(16, np.pi)])
    rho_2 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    res = qai.EinselectedHallucinationFilter(cfg).evaluate(rho_2, cnot_th, probe_fragment_size=4)
    assert res.plateau.redundancy == 16.0
    assert abs(res.inter_fragment_consensus - 1.0) < 1e-12
    assert np.all(res.rejection_scores < 1e-10)
    zero_th = np.zeros((16, 2), dtype=np.float64)
    trap = qai.EinselectedHallucinationFilter(cfg).evaluate(rho_2, zero_th, probe_fragment_size=4)
    assert np.all(trap.rejection_scores > 0.99)


def test_quantum_thermodynamic_demon_ergotropy_landauer_jarzynski() -> None:
    """Maxwell demon extracts exact ergotropy and obeys exact catalytic Landauer & Jarzynski
    equalities.
    """
    h_s = np.diag([0.0, 1.0, 2.5]).astype(np.complex128)
    router = qai.QuantumThermodynamicDemonRouter(
        h_s, h_s, beta_ancilla=2.0, dim_catalyst=2, num_branches=2, beta_gate=4.0
    )
    rho_inv = np.diag([0.1, 0.25, 0.65]).astype(np.complex128)
    res = router.route(rho_inv)
    assert res.ergotropy.ergotropy > 1.0
    assert res.landauer_audit.equality_residual < 1e-11
    assert res.landauer_audit.catalyst_drift_trace_dist < 1e-12
    assert res.fluctuation_report.jarzynski_residual < 1e-12
    assert res.fluctuation_report.crooks_max_log_residual < 1e-11


def test_non_hermitian_nhse_directional_gain_and_ep3_cube_root() -> None:
    """Hatano-Nelson chain achieves disorder-invariant gain (J_R/J_L)^(N-1) and EP3 exhibits 1/3
    slope.
    """
    rng = np.random.default_rng(7)
    chain = qai.HatanoNelsonInferenceChain(
        12,
        asymmetry_g=0.4,
        damping_gamma=0.5,
        disorder_potential=rng.uniform(-0.2, 0.2, 12),
        hopping_t=1.0,
    )
    diag = chain.diagnose(0.0)
    rel_err = (
        abs(diag.directional_gain_ratio - diag.theoretical_gain_ratio) / diag.theoretical_gain_ratio
    )
    assert rel_err < 1e-11
    assert diag.winding_number == 1
    assert diag.mean_slr > 0.85
    ep3 = qai.EP3AnomalySensor(mode="jordan", coupling=1.0)
    sc = ep3.verify_cube_root_scaling()
    assert abs(sc.splitting_loglog_slope - (1.0 / 3.0)) < 1e-4
    assert abs(sc.petermann_loglog_slope - (-4.0 / 3.0)) < 5e-3


def test_kcbs_contextual_paraconsistent_hyperlogic() -> None:
    """KCBS achieves sqrt(5) > 2.0 quantum contextuality and exact paraconsistent non-explosion
    (1.0).
    """
    reasoner = qai.KCBSParaconsistentHyperReasoner(isolated_dim=2)
    rho = np.zeros((5, 5), dtype=np.complex128)
    rho[2, 2] = 0.6
    rho[3, 3] = 0.25
    rho[4, 4] = 0.15
    sh = reasoner.audit_contextuality(rho)
    assert abs(sh.kcbs_value - np.sqrt(5.0)) < 1e-12
    assert abs(sh.contextual_fraction - (2.0 * np.sqrt(5.0) - 4.0)) < 1e-12
    rho_c = reasoner.inject_contradiction(rho, "kcbs_0", "kcbs_2", 0.5)
    inf = reasoner.infer_one_shot(rho_c, context_id=0, evidence_weights=np.array([0.8, 0.2, 0.1]))
    assert inf.explosion_leakage < 1e-14
    assert inf.non_explosion_score > 1.0 - 1e-14


def test_genesis_autopoietic_supermap_core() -> None:
    """GenesisAutopoieticCore preserves CPTP 1-comb, ascends fitness monotonically, and collapses
    via Born rule.
    """
    core = qai.GenesisAutopoieticCore(
        qai.SupermapConfig(
            crystal_time=0.7,
            dilation_eps=0.001,
            coupling=0.1,
            dt=0.1,
            d_in=3,
            d_out=3,
            d_mem=2,
            alpha_clip=0.0001,
            beta_clip=1.0,
            eta_bw=0.6,
            gamma_ergotropy=0.15,
            lambda_dla=0.02,
            lambda_entropy=0.01,
        ),
        seed=42,
    )
    chk = core.supermap.verify_cptp_comb()
    assert chk["choi_tp_err"] < 1e-12
    assert chk["choi_min_eig"] >= -1e-12
    _, chi_tgt = core.compile_inference_choi()
    core.pool.theta += 0.4
    hist = core.autopoietic_fit([chi_tgt], n_steps=10)
    assert all(hist[i + 1].fitness >= hist[i].fitness - 1e-12 for i in range(len(hist) - 1))
    out = core.infer_one_shot(np.array([0.7, -0.4, 0.2]))
    assert abs(float(np.sum(out["born_probs"])) - 1.0) < 1e-12


# ============================================================================
# HQ-QID Pure-Quantum Genesis Tests
# ============================================================================


def test_mbqc_cluster_gflow_and_gme_witnesses() -> None:
    """Verify exact graph-state stabilizers, GME witnesses, and F=1.0 across all 2^4 branches."""
    from openqml.quantumai import MBQCClusterCognitionEngine

    engine = MBQCClusterCognitionEngine(n_qubits=5)
    rep = engine.infer_from_semantic_phases([0.35, 1.15, 0.72, 1.48])
    assert rep.min_stabilizer_expectation > 1.0 - 1e-12
    assert rep.projector_gme_witness < -0.499999
    assert rep.linear_gme_witness < -0.999999
    assert rep.gme_certified is True
    assert rep.n_measurement_branches == 16
    assert rep.min_branch_fidelity > 1.0 - 1e-12
    assert np.isclose(rep.total_branch_probability, 1.0, atol=1e-12)
    assert np.isclose(float(np.sum(rep.output_born_probs)), 1.0, atol=1e-12)


def test_adiabatic_agp_counterdiabatic_and_instanton_tunneling() -> None:
    """Verify exact AGP counterdiabatic shortcut (F -> 1.0) and double-well instanton tunneling."""
    from openqml.quantumai import AdiabaticInstantonReasoningEngine

    engine = AdiabaticInstantonReasoningEngine()
    z = np.diag([1.0, -1.0])
    x = np.fliplr(np.eye(2))
    cd = engine.solve_counterdiabatic_shortcut(
        np.kron(z, np.eye(2)) + np.kron(np.eye(2), z),
        np.kron(x, np.eye(2)) + np.kron(np.eye(2), x),
        total_time=0.25,
        n_steps=600,
    )
    assert cd.cd_ground_fidelity > 0.999999
    assert cd.cd_ground_fidelity > cd.bare_ground_fidelity + 0.5
    assert cd.cd_diabatic_suppression_db > 50.0
    assert np.isclose(float(np.sum(cd.ground_born_probs)), 1.0, atol=1e-12)

    inst = engine.simulate_instanton_tunneling(v0=5.5, well_a=1.25, mass=1.0, n_grid=256, x_max=4.0)
    assert inst.classically_forbidden_energy is True
    assert inst.initial_left_prob > 0.99
    assert inst.peak_right_prob_at_half_period > 0.99
    assert inst.euclidean_instanton_action_se > 4.0


def test_quantum_zeno_gate_free_steering_and_aze_escape() -> None:
    """Verify QZE freezing, QZS subspace dynamics, gate-free geodesic steering, and AZE speedup."""
    from openqml.quantumai import QuantumZenoSteeringEngine

    engine = QuantumZenoSteeringEngine()
    rep = engine.run_full_zeno_steering(_zeno_study())
    assert rep.qze_unmeasured_survival < 1e-6
    assert rep.qze_measured_survival > 0.96
    assert rep.qze_asymptotic_formula_error < 1e-3
    assert rep.qzs_subspace_evolution_error < 0.05
    assert rep.geodesic_steering_target_fidelity > 1.0 - 1e-12
    assert rep.geodesic_steering_survival > 0.97
    assert rep.aze_acceleration_ratio > 1.5
    assert np.isclose(float(np.sum(rep.final_born_probs)), 1.0, atol=1e-12)


def test_wilczek_zee_holonomic_memory_and_jitter_invariance() -> None:
    """Verify E_D === 0 dark subspace, Wilczek-Zee Wilson loop, timing-jitter invariance, and U(2)
    non-commutativity.
    """
    from openqml.quantumai import HolonomicWilczekZeeMemory

    mem = HolonomicWilczekZeeMemory()
    rep = mem.run_holonomic_memory_verification(omega=250.0)
    assert rep.dark_subspace_max_energy < 1e-12
    assert rep.wilson_loop_unitarity_error < 1e-12
    assert rep.schrodinger_vs_holonomy_error < 0.02
    assert rep.timing_jitter_invariance_error < 0.01
    assert rep.non_abelian_commutator_norm > 0.05
    assert rep.dark_subspace_leakage < 1e-3
    assert np.isclose(float(np.sum(rep.memory_born_probs)), 1.0, atol=1e-12)


def test_entanglement_swapping_chsh_tsirelson_and_werner_closure() -> None:
    """Verify 4-qubit BSM swapping (C=1, S=2*sqrt(2)), N-hop Werner closure p^N, and BBPSSW
    distillation.
    """
    from openqml.quantumai import EntanglementSwappingWeb

    web = EntanglementSwappingWeb()
    rep = web.run_swapping_web(n_hops=3, per_hop_p=0.92)
    assert rep.min_bsm_branch_fidelity > 1.0 - 1e-12
    assert rep.swapped_concurrence > 1.0 - 1e-12
    assert np.isclose(rep.swapped_chsh_s, 2.0 * np.sqrt(2.0), atol=1e-12)
    assert rep.chsh_violates_local_realism is True
    assert rep.analytic_closure_error < 1e-12
    assert rep.multihop_chsh_s > 2.0
    assert rep.distilled_fidelity_after > rep.distilled_fidelity_before
    assert np.isclose(float(np.sum(rep.nonlocal_born_probs)), 1.0, atol=1e-12)


def _zeno_study():
    return qai.ZenoStudy(
        1,
        np.pi / 2,
        80,
        1.2,
        200,
        0.62 * np.pi,
        0.85,
        120,
        40,
        2.6,
        0.85,
        0.28,
        tuple(np.linspace(0.35, 2.2, 24)),
    )


def _genesis():
    core = qai.GenesisAutopoieticCore(
        qai.SupermapConfig(
            crystal_time=0.7,
            dilation_eps=0.001,
            coupling=0.1,
            dt=0.1,
            d_in=3,
            d_out=3,
            d_mem=2,
            alpha_clip=0.0001,
            beta_clip=1.0,
            eta_bw=0.6,
            gamma_ergotropy=0.15,
            lambda_dla=0.02,
            lambda_entropy=0.01,
        ),
        seed=42,
    )
    return qai.PureQuantumGenesisBrain(
        mbqc_qubits=5,
        zeno=_zeno_study(),
        total_time=0.25,
        n_steps=600,
        v0=5.5,
        well_a=1.25,
        mass=1.0,
        n_grid=256,
        x_max=4.0,
        omega=250,
        core=core,
        phase_rates=(1, -0.5, 0.25, -0.75, 0),
        repeater_hops=3,
        per_hop_p=0.92,
    )


def _singular():
    return qai.PureQuantumSingularityOrganism(
        genesis=_genesis(),
        theta_a=0.78,
        theta_b=1.05,
        j_coupling=1.0,
        beta=2.0,
        t0=4.0,
        t1=4.0,
        g_shock=-2.5,
        phase_rates=(1, -0.5, 0.35, -0.85, 0.6, -0.25, 0),
        n_majoranas=8,
        lattice_size=6,
        seed=42,
    )


def _phase_study():
    return qai.MIPTStudy(0.02, 0.45, 0.35, 1.35, 0.10, 16, 12)


def _transcendent():
    return qai.PureQuantumTranscendentOrganism(
        qrf_dim=6,
        mipt_qubits=8,
        mipt_study=_phase_study(),
        singularity=_singular(),
        phase_rates=(0.9, -0.4, 0.55, -0.7, 0.3, -0.2, 0),
        seed=42,
        frame=2,
        gkp=qai.GKPNonGaussianCognitionEngine(grid_points=256, half_width=10, delta=0.3),
        delta_q=0.35,
        squeeze=0.7,
        cubic_gamma=0.12,
        p0_target=0.35,
        causal_angle=np.pi / 2,
        depth=14,
        batch=16,
    )


def _scar():
    return qai.QuantumScarMemoryEngine(
        chain_length=10,
        revival_window=(2, 5.5),
        entropy_times=np.linspace(0, 15, 41),
        energy_window=1.5,
        overlap_cutoff=0.005,
    )


def _chaos():
    return qai.QuantumChaosKrylovEngine(
        spin_j=120,
        initial_state=np.eye(64)[21],
        times=np.linspace(0, 10, 51),
        kicks=(0.5, 6.0),
        integrable_fields=(1, -1.05, 0),
        chaotic_fields=(1, -1.05, 0.5),
    )


def _recovery():
    gamma = 0.35
    return qai.PetzBayesianRetrodictionEngine().run_petz_retrodiction_audit(
        state=np.diag([0.4, 0.6]),
        reference=np.eye(2) / 2,
        kraus=[np.diag([1, np.sqrt(1 - gamma)]), np.array([[0, np.sqrt(gamma)], [0, 0]])],
        effects=[np.diag(row) for row in np.eye(2)],
    )


def _omega():
    return qai.PureQuantumOmegaOrganism(
        battery_qubits=4,
        omega=1.0,
        g=1.0,
        hopping_t=1.0,
        pairing_delta=1.0,
        scar=_scar(),
        kitaev_sites=12,
        metrology_spins=12,
        chaos=_chaos(),
        transcendent=_transcendent(),
        phase_rates=(0.8, -0.55, 0.35, -0.75, 0.45, -0.3, 0),
        seed=7,
        theta_act=0.1,
        t_max=20,
        n_steps=401,
        mu_topo=0.2,
        mu_trivial=3.0,
        phi_true=0.07,
        dephasing_gamma=0.2,
        recovery=_recovery(),
    )


def test_pure_quantum_genesis_brain_unified_invariants() -> None:
    """Verify unified 13-component HQ-QID PureQuantumGenesisBrain passes all physics
    invariants.
    """

    brain = _genesis()
    rep = brain.think_one_shot(np.arange(4) / 4)
    assert rep.all_invariants_passed is True
    assert np.isclose(rep.unified_born_sum, 1.0, atol=1e-12)
    assert all(rep.pure_quantum_invariants_passed.values())


# ============================================================================
# HQ-QID Singularity-Frontier Pure-Quantum Organism (19-component) Tests
# ============================================================================


def test_indefinite_causal_order_ocb_and_switch_witness() -> None:
    """Verify exact OCB violation p_succ=(2+sqrt(2))/4 > 0.75 and certified Switch witness < 0."""
    from openqml.quantumai import IndefiniteCausalGravityEngine

    rep = IndefiniteCausalGravityEngine().run_acausal_cognition(theta_a=0.78, theta_b=1.05)
    assert rep.ocb_min_eigenvalue >= -1e-12
    assert np.isclose(rep.ocb_trace, 4.0, atol=1e-12)
    assert rep.ocb_validity_error < 1e-12
    assert np.isclose(rep.ocb_success_prob, (2.0 + np.sqrt(2.0)) / 4.0, atol=1e-12)
    assert rep.ocb_violates_causal_bound is True
    assert rep.switch_witness_value < -1.0
    assert rep.switch_dual_cert_min_eig >= 0.0
    assert rep.switch_dual_subspace_error < 1e-12
    assert rep.acausal_commutator_identity_error < 1e-12
    assert np.isclose(float(np.sum(rep.born_probs)), 1.0, atol=1e-12)


def test_syk4_scrambling_and_traversable_wormhole_teleportation() -> None:
    """Verify exact Majorana Clifford algebra, TFD boost invariance, OTOC decay, and wormhole F >
    2/3.
    """
    from openqml.quantumai import TraversableWormholeSYKEngine

    rep = TraversableWormholeSYKEngine(
        n_majoranas=8, seed=42, j_coupling=1.0
    ).run_wormhole_teleportation(beta=2.0, t0=4.0, t1=4.0, g_shock=-2.5)
    assert rep.clifford_algebra_error < 1e-12
    assert rep.tfd_boost_invariance_error < 1e-12
    assert np.isclose(rep.otoc_initial, 1.0, atol=1e-12)
    assert abs(rep.otoc_scrambled) < 0.2
    assert rep.wormhole_mutual_info_bits > 0.2
    assert rep.no_wormhole_mutual_info_bits < 1e-10
    assert rep.exceeds_classical_teleport_limit is True
    assert np.isclose(float(np.sum(rep.decoded_born_probs)), 1.0, atol=1e-12)


def test_xcube_fracton_gsd_immobility_and_planon_readout() -> None:
    """Verify X-Cube k=6L-3 GSD, exact [A_c,B_v]=0, fracton immobility barrier, and Born axiom
    readout.
    """
    from openqml.quantumai import FractonSubsystemMemoryEngine

    rep = FractonSubsystemMemoryEngine().run_fracton_memory(axiom_bits=(1, 0, 1, 1))
    assert rep.gsd_exact_6L_minus_3 is True
    assert rep.gsd_logical_qubits_by_L == {2: 9, 3: 15, 4: 21}
    assert rep.stabilizer_commutation_violations == 0
    assert rep.single_z_quadrupole_weight == 4
    assert rep.planar_parity_leak == 0
    assert rep.isolated_fracton_min_1step_weight == 3
    assert rep.planon_zero_barrier_hops == 4
    assert rep.recovered_axiom_bits == (1, 0, 1, 1)
    assert np.isclose(rep.readout_born_probability, 1.0, atol=1e-12)


def test_tsvf_aav_weak_values_cheshire_cat_and_pigeonhole() -> None:
    """Verify AAV weak value > 10 matching FFT pointer, exact Cheshire Cat, and Quantum
    Pigeonhole.
    """
    from openqml.quantumai import TwoStateWeakValueEngine

    rep = TwoStateWeakValueEngine().run_tsvf_cognition(eps=0.05)
    assert rep.aav_weak_value > 19.0
    assert rep.pointer_relative_error < 1e-3
    assert np.isclose(rep.cheshire_pi_left, 1.0, atol=1e-12)
    assert np.isclose(rep.cheshire_pi_right, 0.0, atol=1e-12)
    assert np.isclose(rep.cheshire_spin_left, 0.0, atol=1e-12)
    assert np.isclose(rep.cheshire_spin_right, 1.0, atol=1e-12)
    assert rep.pigeonhole_max_same_box_prob < 1e-12
    assert np.isclose(float(np.sum(rep.retrocausal_abl_probs)), 1.0, atol=1e-12)


def test_quantum_bio_radical_pair_and_fmo_enaqt_router() -> None:
    """Verify Haberkorn magnetic compass anisotropy > 0.05, non-monotonic FMO ENAQT, and
    Y-router.
    """
    from openqml.quantumai import QuantumBioRadicalPairEngine

    rep = QuantumBioRadicalPairEngine().run_quantum_bio_enaqt()
    assert rep.rpm_compass_anisotropy > 0.20
    assert rep.enaqt_optimal_efficiency > rep.enaqt_coherent_efficiency * 2.5
    assert rep.enaqt_optimal_efficiency > rep.enaqt_zeno_high_gamma_efficiency * 10.0
    assert rep.router_selectivity_0deg > 20.0
    assert np.isclose(float(np.sum(rep.router_born_probs_0deg)), 1.0, atol=1e-12)
    assert np.isclose(float(np.sum(rep.router_born_probs_90deg)), 1.0, atol=1e-12)


def test_non_invertible_kw_symmetry_and_chiral_gnvw_qca() -> None:
    """Verify exact D^dag D = I + eta, [D, H_Ising(1)] = 0, and local-circuit-invariant GNVW =
    +1.0.
    """
    from openqml.quantumai import NonInvertibleQCACognitionEngine

    rep = NonInvertibleQCACognitionEngine(lattice_size=6, seed=7).run_categorical_qca_cognition()
    assert rep.kw_fusion_error < 1e-12
    assert rep.kw_translation_fusion_error < 1e-12
    assert rep.kw_critical_commutator_error < 1e-12
    assert rep.kw_kernel_dim == 32
    assert rep.kw_odd_sector_annihilation_error < 1e-12
    assert np.isclose(rep.gnvw_shift_index_vn, 1.0, atol=1e-10)
    assert np.isclose(rep.gnvw_local_index_vn, 0.0, atol=1e-10)
    assert np.isclose(rep.gnvw_chiral_interacting_index_vn, 1.0, atol=1e-10)
    assert np.isclose(rep.gnvw_chiral_interacting_index_renyi2, 1.0, atol=1e-10)
    assert np.isclose(float(np.sum(rep.decision_born_probs)), 1.0, atol=1e-12)


def test_pure_quantum_singularity_19_pillar_organism() -> None:
    """Verify unified 19-component HQ-QID PureQuantumSingularityOrganism passes all
    invariants.
    """

    rep = _singular().synthesize_one_shot(np.arange(4) / 4)
    assert rep.all_invariants_passed is True
    assert all(rep.invariants_passed.values())
    assert np.isclose(rep.unified_born_sum, 1.0, atol=1e-12)


def test_qutrit_wigner_negativity_and_mana() -> None:
    """Verify qutrit (d=3) Wigner frame axioms, Strange/Norrell mana = log2(5/3), Clifford
    invariance, & depol monotonicity.
    """
    from openqml.quantumai import MagicWignerCognitionEngine

    rep = MagicWignerCognitionEngine().cognitive_interference_collapse(np.arange(4) / 4, seed=42)
    assert rep.frame_trace_err < 1e-12
    assert rep.frame_ortho_err < 1e-12
    assert rep.frame_completeness_err < 1e-12
    assert rep.frame_hermiticity_err < 1e-12
    assert abs(rep.mana_zero) < 1e-12
    assert abs(rep.mana_plus) < 1e-12
    assert np.isclose(rep.mana_strange, np.log2(5.0 / 3.0), atol=1e-12)
    assert np.isclose(rep.mana_norrell, np.log2(5.0 / 3.0), atol=1e-12)
    assert rep.min_wigner_strange < -0.30
    assert rep.clifford_f3_delta < 1e-12
    assert rep.clifford_s3_delta < 1e-12
    assert rep.depol_strictly_monotone is True
    assert rep.depol_vanishes_above_threshold is True
    assert np.isclose(sum(rep.born_probs), 1.0, atol=1e-12)


def test_quantum_reference_frame_entanglement_relativity() -> None:
    """Verify Z_6 perspective-neutral constraint, S_A(B:C)=0 -> S_C(A:B)=log2(6), & Dirac
    observable covariance.
    """
    from openqml.quantumai import QuantumReferenceFrameEngine

    rep = QuantumReferenceFrameEngine(d=6).switch_frame_and_collapse(x_b0=2, seed=42)
    assert rep.constraint_err < 1e-12
    assert rep.unitarity_err < 1e-12
    assert rep.perspective_neutral_match_err < 1e-12
    assert abs(rep.entropy_frame_a) < 1e-12
    assert np.isclose(rep.entropy_frame_c, np.log2(6.0), atol=1e-12)
    assert rep.dirac_commutator_err < 1e-12
    assert rep.observable_covariance_err < 1e-12
    assert rep.born_frame_discrepancy < 1e-12
    assert rep.born_pn_discrepancy < 1e-12
    assert rep.post_collapse_covariance_err < 1e-12
    assert rep.post_collapse_constraint_err < 1e-12


def test_pseudotelepathy_mermin_peres_and_ghz() -> None:
    """Verify Mermin-Peres P_win = 1.0 (> 8/9), GHZ-Mermin P_win = 1.0 (> 0.75), no-signaling, &
    9/9 Born consensus.
    """
    from openqml.quantumai import PseudoTelepathyConsensusEngine

    rep = PseudoTelepathyConsensusEngine().run_consensus_audit(seed=42)
    assert rep.mp_algebra_err < 1e-12
    assert np.isclose(rep.mp_mean_win_prob, 1.0, atol=1e-12)
    assert np.isclose(rep.mp_min_win_prob, 1.0, atol=1e-12)
    assert rep.mp_mean_win_prob > rep.mp_classical_ceiling
    assert np.isclose(rep.ghz_mean_win_prob, 1.0, atol=1e-12)
    assert np.isclose(rep.ghz_min_win_prob, 1.0, atol=1e-12)
    assert rep.ghz_mean_win_prob > rep.ghz_classical_ceiling
    assert rep.born_consensus_hits == 9
    assert rep.no_signaling_err < 1e-12


def test_cv_gkp_qec_and_non_gaussian_cubic_phase() -> None:
    """Verify CV GKP orthogonality, modular shift QEC fidelity > 0.99, & cubic-phase Wigner
    negativity.
    """
    from openqml.quantumai import GKPNonGaussianCognitionEngine

    rep = GKPNonGaussianCognitionEngine(
        grid_points=256, half_width=10.0, delta=0.3
    ).run_phase_space_cycle(delta_q=0.35, r_squeeze=0.70, cubic_gamma=0.12, p0_target=0.35)
    assert rep.logical_overlap_sq < 1e-3
    assert rep.syndrome_err < 1e-4
    assert rep.gkp_fidelity_after > 0.99
    assert rep.gkp_fidelity_after > rep.gkp_fidelity_before
    assert rep.gkp_fidelity_after > rep.coherent_unencoded_fidelity
    assert rep.voronoi_bit0_prob > 0.98
    assert rep.wigner_min_cubic < -0.02
    assert rep.wigner_neg_vol_cubic > 0.1
    assert np.isclose(rep.wigner_norm_cubic, 1.0, atol=1e-3)
    assert np.isclose(sum(rep.born_logical_probs), 1.0, atol=1e-12)


def test_quantum_causal_do_calculus_and_coherent_intervention() -> None:
    """Verify QSCM separation of classical CC, entangled CC (S(A|B)=-1), direct cause, & coherent
    vs incoherent do.
    """
    from openqml.quantumai import QuantumCausalDoCalculusEngine

    rep = QuantumCausalDoCalculusEngine().run_causal_do_calculus(theta=np.pi / 2.0)
    assert rep.classical_common_cause.label == "classical_common_cause"
    assert rep.classical_common_cause.conditional_entropy >= -1e-12
    assert rep.entangled_common_cause.label == "entangled_common_cause"
    assert np.isclose(rep.entangled_common_cause.conditional_entropy, -1.0, atol=1e-12)
    assert np.isclose(rep.entangled_common_cause.coherent_info, 1.0, atol=1e-12)
    assert rep.entangled_common_cause.choi_influence < 1e-12
    assert rep.direct_quantum_cause.label == "direct_quantum_cause"
    assert np.isclose(rep.direct_quantum_cause.do_trace_distance, 2.0, atol=1e-12)
    assert rep.incoh_delta_p < 1e-12
    assert rep.coh_delta_p > 0.70
    assert np.isclose(rep.coh_post_purity, 1.0, atol=1e-12)
    assert np.isclose(rep.coh_state_steer_dist, 2.0, atol=1e-12)


def test_mipt_dynamical_qec_and_soc_horizon() -> None:
    """Verify MIPT volume-law QEC (p=0.02) vs area-law purification (p=0.45) and SOC critical
    relaxation.
    """
    from openqml.quantumai import MIPTCriticalCognitionEngine

    rep = MIPTCriticalCognitionEngine(n_system_qubits=8).run_mipt_audit(
        depth=14, batch=16, seed=42, study=_phase_study()
    )
    assert rep.volume_law_s_ancilla > 0.50
    assert rep.area_law_s_ancilla < 0.15
    assert rep.volume_law_s_half > rep.area_law_s_half + 1.5
    assert rep.soc_p_final < rep.soc_p_initial


def test_pure_quantum_transcendent_25_pillar_organism() -> None:
    """Verify unified 25-component HQ-QID PureQuantumTranscendentOrganism passes all
    invariants.
    """

    rep = _transcendent().synthesize_one_shot(np.arange(4) / 4)
    assert rep.all_invariants_passed is True
    assert all(rep.invariants_passed.values())
    assert np.isclose(rep.unified_born_sum, 1.0, atol=1e-12)


def test_quantum_battery_superabsorption_and_ergotropy() -> None:
    """Verify norm-matched collective LMG/GHZ supercharging power advantage & spectral-sorting
    ergotropy.
    """
    from openqml.quantumai import QuantumBatterySuperabsorptionEngine

    rep = QuantumBatterySuperabsorptionEngine(n_qubits=4, omega=1.0, g=1.0).run_supercharging_cycle(
        theta_act=0.1
    )
    assert np.isclose(rep.norm_par, rep.norm_lmg, atol=1e-12)
    assert np.isclose(rep.norm_par, rep.norm_ghz, atol=1e-12)
    assert rep.lmg_power_ratio > 1.3
    assert rep.ghz_power_ratio > 3.5
    assert rep.lmg_time_speedup > 1.3
    assert rep.ergotropy_charged > 0.0
    assert rep.ergotropy_entangled > 0.0
    assert abs(rep.ergotropy_thermal) < 1e-12
    assert abs(rep.ergotropy_passive) < 1e-12
    assert rep.entangled_activated is True
    assert rep.thermal_activated is False
    assert np.isclose(sum(rep.born_probs), 1.0, atol=1e-12)


def test_scar_blockade_basis_and_dense_memory_admission():
    from openqml import ResourceError

    options = dict(
        revival_window=(0.1, 0.9), entropy_times=[0.5], energy_window=1.0, overlap_cutoff=0.1
    )
    for length in (2, 4, 6, 8):
        chain = qai.QuantumScarMemoryEngine(length, **options)
        expected = [i for i in range(1 << length) if not (i & ((i << 1) | (i >> (length - 1))))]
        np.testing.assert_array_equal(chain.basis, expected)
        diff = chain.basis[:, None] ^ chain.basis[None, :]
        np.testing.assert_array_equal(chain.H_pxp, (diff != 0) & ((diff & (diff - 1)) == 0))
    with pytest.raises(ResourceError):
        qai.QuantumScarMemoryEngine(10000, max_memory_mb=1, **options)


def test_krylov_dimension_and_single_mode_depend_on_the_supplied_state():
    from openqml import ValidationError

    options = dict(
        spin_j=4,
        times=[0, 1],
        kicks=(0.4, 2.0),
        integrable_fields=(1, 0, 0),
        chaotic_fields=(1, 0, 0.3),
    )
    for n in (1, 3, 5):
        engine = qai.QuantumChaosKrylovEngine(initial_state=np.eye(1, 1 << n)[0], **options)
        assert engine.L == n
        np.testing.assert_array_equal(engine.run_chaos_krylov_audit().born_probs, [1.0])
    with pytest.raises(ValidationError):
        qai.QuantumChaosKrylovEngine(initial_state=np.ones(3) / np.sqrt(3), **options)


def test_pxp_quantum_many_body_scars_eth_violation() -> None:
    """Verify PXP Fibonacci subspace (L=10 -> dim=123), |Z_2> revival F > 0.65 vs thermal decay."""

    rep = _scar().run_scar_revival_audit(t_max=20.0, n_steps=401)
    assert len(rep.born_probs) == rep.fibonacci_dim
    assert rep.fibonacci_dim == 123
    assert rep.scar_revival_fidelity > 0.65
    assert rep.thermal_mean_late_fidelity < 0.25
    assert rep.scar_mean_entropy < rep.thermal_mean_entropy
    assert rep.scar_zero_eigenstate_entropy < rep.mid_spectrum_thermal_mean_entropy
    assert np.isclose(sum(rep.born_probs), 1.0, atol=1e-12)


def test_kitaev_majorana_zero_modes_and_ising_braiding() -> None:
    """Verify Kitaev topological edge modes (E0 < 1e-4) vs trivial gap (E0 > 0.9) & Ivanov
    braiding.
    """
    from openqml.quantumai import MajoranaZeroModeBraidingEngine

    rep = MajoranaZeroModeBraidingEngine(
        n_sites=12, hopping_t=1.0, pairing_delta=1.0
    ).run_majorana_braiding_audit(mu_topo=0.2, mu_trivial=3.0)
    assert rep.topo_zero_energy < 1e-4
    assert rep.topo_edge_weight_2site > 0.99
    assert rep.trivial_min_energy > 0.9
    assert rep.yang_baxter_err < 1e-12
    assert rep.non_abelian_commutator_norm > 1.5
    assert rep.ising_quarter_turn_err < 1e-12
    assert rep.parity_commutator_err < 1e-12
    assert rep.post_collapse_even_sector_err < 1e-12
    assert np.isclose(sum(rep.born_parity_probs), 1.0, atol=1e-12)


def test_quantum_metrology_heisenberg_limit_and_oat() -> None:
    """Verify SQL F_Q=N, Heisenberg Limit F_Q=N^2, OAT Wineland xi_R^2 < 0.35, & parity F_C=N^2."""
    from openqml.quantumai import QuantumMetrologyHeisenbergEngine

    rep = QuantumMetrologyHeisenbergEngine(n_spins=12).run_heisenberg_sensing(
        phi_true=0.07, dephasing_gamma=0.2
    )
    assert rep.su2_commutator_err < 1e-12
    assert np.isclose(rep.css_qfi, 12.0, atol=1e-10)
    assert np.isclose(rep.ghz_qfi, 144.0, atol=1e-10)
    assert np.isclose(rep.heisenberg_gain_ratio, 12.0, atol=1e-10)
    assert rep.oat_wineland_xi_r2 < 0.35
    assert rep.oat_squeezing_db > 4.5
    assert rep.oat_anti_squeezed_qfi > 12.0
    assert np.isclose(rep.parity_classical_fisher_info, 144.0, atol=1e-8)
    assert np.isclose(sum(rep.born_parity_probs), 1.0, atol=1e-12)


def test_quantum_kicked_top_chaos_and_krylov_complexity() -> None:
    """Verify QKT regular-to-chaotic <r> transition & Lanczos Krylov chaotic spreading."""

    rep = _chaos().run_chaos_krylov_audit()
    assert rep.qkt_unitarity_err_regular < 1e-12
    assert rep.qkt_unitarity_err_chaotic < 1e-12
    assert rep.spectral_transition_delta > 0.08
    assert rep.krylov_norm_err_integrable < 1e-12
    assert rep.krylov_norm_err_chaotic < 1e-12
    assert rep.krylov_peak_chaotic > rep.krylov_peak_integrable
    assert np.isclose(sum(rep.born_probs), 1.0, atol=1e-12)


def test_universal_petz_recovery_and_bayesian_retrodiction() -> None:
    """Check Petz fixed points and posteriors for the supplied damping channel."""
    rep = _recovery()
    assert rep.tp_err < 1e-12
    assert rep.choi_min_eigenvalue >= -1e-12
    assert rep.fixed_point_err < 1e-12
    assert rep.dpi_drop_delta_d >= -1e-12
    np.testing.assert_allclose(rep.bures_distance**2, 2 * (1 - rep.petz_recovered_fidelity))
    assert rep.petz_recovered_fidelity > rep.noisy_fidelity
    assert rep.functorial_composition_err < 1e-12
    assert rep.bayesian_total_prob_err < 1e-12
    assert np.isclose(sum(rep.born_probs), 1.0, atol=1e-12)


def test_pure_quantum_omega_31_pillar_organism() -> None:
    """Verify unified 31-component HQ-QID PureQuantumOmegaOrganism passes all invariants."""

    rep = _omega().synthesize_one_shot(np.arange(4) / 4)
    assert len(rep.unified_born_distribution) >= len(rep.chaos_krylov.born_probs) > 4
    assert np.sum(rep.unified_born_distribution[4:]) > 0
    assert rep.all_invariants_passed is True
    assert all(rep.invariants_passed.values())
    assert np.isclose(rep.unified_born_sum, 1.0, atol=1e-12)


def test_gqsp_qsvt_block_encoding_spectral_holonomy() -> None:
    """Verify Component 32: Block-Encoding, QSVT Chebyshev T_1..T_4, and GQSP spectral filtering."""

    stim = [0.72, -0.45, 0.88, 0.31, -0.62, 0.54, 0.19, -0.77]
    rep = _spectral_filter().evaluate(stim)
    assert rep.block_encoding_unitarity_err < 1e-12
    assert rep.block_encoding_extraction_err < 1e-12
    assert rep.qsvt_chebyshev_max_err < 1e-12
    assert rep.gqsp_unitarity_err < 1e-11
    assert rep.gqsp_spectral_filter_err < 1e-10
    assert rep.high_subspace_weight_before == pytest.approx(0.5, abs=1e-6)
    assert rep.high_subspace_weight_after > 0.99
    assert rep.low_subspace_weight_after < 0.01
    assert np.isclose(sum(rep.born_probabilities), 1.0, atol=1e-12)


def test_kerr_cat_bosonic_exponential_noise_bias() -> None:
    """Verify Component 33: Two-Photon Kerr-Cat exponential noise bias (>10^7) & bias-preserving
    Z(pi/2).
    """
    from openqml.quantumai import BosonicKerrCatReservoirEngine

    stim = [0.72, -0.45, 0.88, 0.31]
    rep = BosonicKerrCatReservoirEngine(n_fock=30, kerr=1.0).evaluate(
        stim, alpha_low=1.0, alpha_high=2.0
    )
    assert rep.splitting_suppression_ratio > 80.0
    assert rep.excited_state_gap > 10.0
    assert rep.noise_bias_high > 1e7
    assert rep.noise_bias_high > rep.noise_bias_low * 1e4
    assert rep.z_gate_fidelity > 0.9999
    assert rep.z_gate_leakage < 1e-4
    assert abs(rep.z_gate_relative_phase_rad - np.pi / 2.0) < 1e-3
    assert np.isclose(sum(rep.born_probabilities), 1.0, atol=1e-12)


def _floquet():
    return qai.FloquetHoneycombDynamicalQECEngine(
        [[(0, 1), (2, 3), (4, 5)], [(1, 2), (3, 4), (5, 0)], [(0, 3), (1, 4), (2, 5)]],
        x_site=0,
        z_site=2,
    )


def _spectral_filter():
    from openqml.quantumai import QuantumSingularValueHolonomyEngine

    positive = np.linspace(0.38, 0.82, 4)
    theta = np.pi * (np.arange(256) + 0.5) / 256
    target = 0.88 / (1 + np.exp(-8.5 * (np.cos(theta) - 0.06)))
    coeffs = (2 / len(theta)) * (np.cos(np.outer(np.arange(9), theta)) @ target)
    coeffs[0] /= 2
    coeffs *= min(1, 0.92 / np.max(np.abs(np.fft.fft(coeffs, 2048))))
    return QuantumSingularValueHolonomyEngine(
        spectrum=np.r_[-positive[::-1], positive],
        coefficients=coeffs,
        evolution_time=1.15,
        effective_basis=np.eye(8)[:, :4],
    )


def _continuum_inputs():
    return dict(
        floquet=_floquet(),
        gqsp=_spectral_filter(),
        kerr_cat=qai.BosonicKerrCatReservoirEngine(n_fock=30, kerr=1.0),
    )


def test_floquet_honeycomb_dynamical_qec_isg() -> None:
    """Check the six-qubit Floquet code stabilizer rank and deterministic syndromes."""

    stim = [0.72, -0.45, 0.88, 0.31, -0.62, 0.54]
    rep = _floquet().evaluate(stim)
    assert rep.max_commutator_norm < 1e-12
    assert rep.plaquette_product_err < 1e-12
    assert rep.isg_rank == 4
    assert rep.logical_qubits_k == 2
    assert rep.syndrome_integrity_score == 1.0
    assert abs(rep.x_fault_delta_wx) < 1e-10
    assert rep.x_fault_delta_wy == -1.0
    assert rep.x_fault_delta_wz == -1.0
    assert rep.z_fault_delta_pair == -1.0
    assert rep.z_fault_delta_wx == -1.0
    assert rep.z_fault_delta_wy == -1.0
    assert np.isclose(sum(rep.born_probabilities), 1.0, atol=1e-12)


def test_sovereign_quantum_continuum_34_pillar_deep_coupling() -> None:
    """Verify HQ-QID 34-component 4-stage deep state-level coupling + ablation + Born
    collapse.
    """
    from openqml.quantumai import SovereignQuantumContinuum

    stim = [0.72, -0.45, 0.88, 0.31, -0.62, 0.54, 0.19, -0.77]
    rep = SovereignQuantumContinuum(
        omega=_omega(), alpha_low=1.0, alpha_high=2.0, prior_mix=0.15, **_continuum_inputs()
    ).deliberate(stim, initial_state=np.eye(4)[-1])
    assert rep.pillar_count == 34
    assert rep.physical_invariants_passed is True
    dc = rep.deep_coupling
    assert dc.braid_commutator_frobenius == pytest.approx(2.0, abs=1e-12)
    assert dc.switch_unitary_commutator_norm > 0.5
    assert dc.switch_control_p_minus > 0.01
    assert dc.switch_p_minus_abs_err < 1e-12
    assert dc.switch_commuting_ablation_p_minus < 1e-12
    assert dc.petz_recovered_uhlmann_fidelity > dc.noisy_uhlmann_fidelity + 0.10
    assert dc.coupled_vs_uncoupled_advantage > 0.10
    assert np.isclose(sum(rep.unified_born_probabilities), 1.0, atol=1e-12)


def test_hyper_coupled_8_stage_state_to_state_continuum() -> None:
    """Verify HQ-QID 8-stage live state-to-state isometric continuum & 5-way causal
    ablations.
    """
    from openqml.quantumai import HyperCoupledQuantumContinuum

    stim = [0.72, -0.45, 0.88, 0.31, -0.62, 0.54, 0.19, -0.77]
    rep = HyperCoupledQuantumContinuum(
        alpha=2.0,
        drive_strength=0.05,
        battery=qai.QuantumBatterySuperabsorptionEngine(n_qubits=4, omega=1.0, g=1.0),
        chaos=_chaos(),
        scar=_scar(),
        metrology=qai.QuantumMetrologyHeisenbergEngine(n_spins=12),
        **_continuum_inputs(),
    ).run_continuum(
        stim,
        seed=7,
        theta_act=0.1,
        recovery_mix=0.15,
        fault_probability=0.35,
        photon_loss=0.02,
        t_max=20,
        n_steps=401,
        dephasing_gamma=0.2,
    )
    assert rep.stage_count == 8
    assert rep.pillar_count == 34
    assert rep.all_couplings_verified is True
    # Exact isometric embeddings across Hilbert spaces
    assert rep.spectral_isometry_err < 1e-12
    assert rep.floquet_isometry_err < 1e-12
    assert rep.kerr_isometry_err < 1e-12
    # 5-way causal ablation assertions
    ab = rep.ablations
    assert ab.gqsp_high_weight_coupled > 0.99 and ab.gqsp_high_weight_ablated < 0.55
    assert ab.switch_p_minus_coupled > 0.01 and ab.switch_p_minus_ablated < 1e-12
    assert ab.petz_fidelity_gain > 0.05
    assert ab.floquet_fidelity_coupled > 0.999999 and ab.floquet_fidelity_gain > 0.30
    assert ab.bosonic_bitflip_suppression_ratio > 100.0
    assert rep.scar_protected_fidelity > rep.thermal_ablated_fidelity + 0.20
    assert rep.heisenberg_qfi == pytest.approx(144.0, abs=1e-9)
    assert np.isclose(sum(rep.born_probabilities), 1.0, atol=1e-12)


def test_sovereign_pure_quantum_intelligence() -> None:
    """Verify HQ-QID autonomous Lie/Stiefel learning, unbroken blind Petz, pure POVM & 4 real
    tasks.
    """
    from scipy.linalg import expm

    from openqml.quantumai import PureQuantumIntelligence

    shift = np.roll(np.eye(4), 1, axis=0)
    noise = expm(0.25 * (shift - shift.T))
    # A single zero-angle signal gate is a Z disturbance on the switch.
    settings = optical_inputs(optical_code(), 42)
    settings["gqsp_angles"] = np.zeros((1, 2))
    optical = qai.UnbrokenBlindPetzOpticalChannel(**settings)
    rep = PureQuantumIntelligence(
        optical, init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8
    ).run_autonomous_intelligence_suite(
        classification(),
        noise_operators=[noise],
        memory_steps=90,
        memory_rate=0.6,
        probe_weight=1.8,
        epochs=50,
        lr_token=0.65,
        lr_sem=0.45,
        lie_decay=0.90,
    )
    assert rep.all_invariants_passed is True
    # 1. Exact Hilbert-space invariants
    assert rep.total_stinespring_isometry_err < 1e-12
    assert rep.stiefel_cptp_err < 1e-12
    assert rep.blind_petz_tp_err < 1e-11
    assert rep.povm_completeness_err < 1e-12
    assert rep.blind_petz_state_independent is True
    # 2. Autonomous pure-quantum learning convergence
    assert rep.hamiltonian_final_risk < rep.hamiltonian_initial_risk * 0.1
    assert rep.stiefel_qam_final_loss < rep.stiefel_qam_initial_loss
    # 3. Four real intelligence benchmarks
    assert rep.train_accuracy == 1.0
    assert rep.unseen_test_accuracy == 1.0
    assert rep.order_discrimination_accuracy == 1.0
    assert rep.order_min_frobenius_distance > 0.20
    assert rep.qam_recall_accuracy == 1.0
    assert rep.qam_mean_fidelity_after > rep.qam_mean_fidelity_before
    assert rep.entailment_accuracy == 1.0
    assert rep.entailment_min_margin > 0.15
    # 4. Blind Petz fidelity recovery & pure Born POVM normalization
    assert rep.blind_petz_mean_fidelity_gain > 0.50
    assert np.isclose(rep.sample_born_sum, 1.0, atol=1e-12)


def test_apex_autonomous_coevolving_intelligence() -> None:
    """Verify HQ-QID Quotient-QNG, Co-Trained GQSP+POVM, Super-Petz, Lindblad QAM, QEWC &
    Sasaki logic.
    """
    from openqml.quantumai import ApexAutonomousQuantumIntelligence
    from openqml.quantumai.quantum_apex_autonomous import SuperPetzCoTrainableOpticalPipeline

    optical = SuperPetzCoTrainableOpticalPipeline(**optical_inputs(optical_code(), 42))
    rep = ApexAutonomousQuantumIntelligence(
        optical, cooling(), init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8
    ).run_apex_suite(
        classification(),
        epochs=50,
        lr_token=0.64,
        lr_sem=0.48,
        lie_decay=0.90,
        optical_steps=16,
        lr_gqsp=0.08,
        lr_povm=0.25,
        depolarization=0.45,
        continual=qai.ContinualSchedule((30, 34), 0.58, (0.48, 0.75), 0.08, 16.0, 8.0),
        probe=context_probe(4),
    )
    assert rep.all_invariants_passed is True
    assert rep.total_stinespring_isometry_err < 1e-12
    assert rep.super_petz_tp_err < 1e-12
    assert rep.stiefel_povm_completeness_err < 1e-12
    assert rep.lindblad_cooling_cptp_err < 1e-12
    assert rep.blind_recovery_state_independent is True
    assert rep.super_petz_uhlmann_fidelity > rep.standard_blind_petz_fidelity + 0.05
    assert rep.train_accuracy == 1.0
    assert rep.unseen_ood_accuracy == 1.0
    assert rep.order_discrimination_accuracy == 1.0
    assert rep.lindblad_qam_recall_accuracy == 1.0
    assert rep.lindblad_qam_fidelity_gain > 0.40
    assert rep.entailment_accuracy == 1.0
    assert rep.qewc_phase_a_after_phase_b == 1.0
    assert rep.qewc_phase_b_after == 1.0
    assert rep.qewc_forgetting_reduction > 0.30
    assert rep.orthocomplement_err < 1e-14
    assert rep.sasaki_contextual_asymmetry > 0.05
    assert rep.multihop_analogy_fidelity > 0.999999
    assert np.isclose(rep.sample_born_sum, 1.0, atol=1e-12)


def test_singularity_autonomous_intelligence() -> None:
    """Verify HQ-QID Biconvex Stiefel Blind QEC, Rotated Petz, Multi-Scale Magnus OOD,
    3-Task Full-SLD-QFIM QCL, Unconditional CPTP QAM, SSL+Holevo Curiosity, and Learned SU(8)
    Reasoning.
    """
    from openqml.quantumai import QuantumSingularityAutonomous

    data, relations = singularity()
    probe = " ".join(data.order_pairs[0][0].split()[::4])
    setup, analysis = singularity_parameters(len(data.domain_names))
    rep = QuantumSingularityAutonomous(**setup).run_full_singularity_benchmark(
        data,
        relations,
        commutator_probe=probe,
        epochs=75,
        relation_steps=360,
        relation_lr=0.38,
        **analysis,
    )
    # Manifold & exact analytical gradient invariants
    assert rep.biconvex_code_isometry_err < 1e-12
    assert rep.biconvex_recovery_tp_err < 1e-12
    assert rep.rotated_petz_tp_err < 1e-11
    assert rep.stiefel_povm_completeness_err < 1e-12
    assert rep.gqsp_analytic_grad_err < 1e-8
    assert rep.magnus_analytic_grad_err < 1e-8
    assert rep.unconditional_qam_cptp_err < 1e-12
    assert rep.unconditional_qam_fixed_point_err < 1e-12
    assert rep.relation_unitarity_err < 1e-12

    # Component 1: 5-way strictly blind QEC + Knill-Laflamme residual collapse
    assert rep.blind_standard_petz_fidelity > rep.blind_noisy_fidelity + 0.25
    assert rep.blind_rotated_petz_fidelity > rep.blind_noisy_fidelity + 0.25
    assert rep.blind_super_petz_fidelity > rep.blind_standard_petz_fidelity + 0.02
    assert rep.blind_biconvex_stiefel_fidelity > 0.985
    assert rep.biconvex_gain_over_super_petz > 0.12
    assert rep.kl_residual_biconvex_code < 0.25 * rep.kl_residual_fixed_code

    # Component 2: Multi-scale non-commutative Magnus + morphological OOV OOD + BCH + Polysemy
    assert rep.train_accuracy == 1.0
    assert rep.unseen_ood_accuracy >= 0.85
    assert rep.word_order_accuracy == 1.0
    assert rep.word_order_min_trace_dist > 0.05
    assert rep.magnus_spectral_budget < np.pi
    assert rep.bch_swap_diff > 0.01 and rep.bch_comm_norm > 0.01
    assert rep.polysemy_luders_order_witness > 0.15
    assert rep.polysemy_entropy_drop_bits > 0.8

    # Component 3: 3-Task Full-SLD-QFIM QCL outperforms naive sequential forgetting
    assert rep.qcl_full_qewc_acc > rep.qcl_naive_acc + 0.15
    assert rep.qcl_full_qewc_bwt > rep.qcl_naive_bwt + 0.40
    assert rep.qcl_hybrid_nullspace_acc > rep.qcl_naive_acc + 0.15
    assert rep.qcl_hybrid_nullspace_bwt > rep.qcl_naive_bwt + 0.40

    # Component 4: True unconditional CPTP QAM (ZERO argmax) + SSL + Holevo curiosity
    assert rep.unconditional_qam_fid_gain > 0.40
    assert rep.bosonic_3lobe_fid_after > rep.bosonic_3lobe_fid_before + 0.10
    assert rep.ssl_pos_overlap_after > 0.90
    assert rep.ssl_contrastive_margin_gain > 0.50
    assert rep.curiosity_selected_novel is True
    assert rep.curiosity_novel_holevo > rep.curiosity_redundant_holevo + 0.30

    # Component 5: Learned SU(8) relational reasoning + certified tripartite entanglement witness
    assert rep.relation_1hop_train_fid_final > 0.99
    assert rep.relation_zero_shot_2hop_acc == 1.0
    assert rep.relation_zero_shot_analogy_acc == 1.0
    assert rep.tripartite_min_ppt_witness > 0.30
    assert rep.tripartite_gme_witness > 0.15
    assert rep.entailment_accuracy == 1.0
    assert np.isclose(sum(rep.sample_born_probs), 1.0, atol=1e-12)


def test_omega_closedloop_intelligence():
    from openqml.quantumai import QuantumOmegaClosedLoop

    rep = QuantumOmegaClosedLoop().run_full_closedloop_benchmark(
        closedloop(), seed=21, readout=closedloop_readout(), **closedloop_studies()
    )
    metrics = json.loads(json.dumps(rep.to_dict(), allow_nan=False))
    assert metrics["ssl_ood_pretrained_acc"] == rep.ssl_ood_pretrained_acc

    # Component 1: Adaptive Mirrored Polar-MM Petz & KL-Collapse Biconvex Seesaw
    assert rep.f_sigma_polar > rep.f_sigma_std + 0.08
    assert rep.blind_polar_petz_fid > rep.blind_std_petz_fid + 0.08
    assert rep.blind_polar_petz_fid > rep.blind_raw_fid + 0.15
    assert rep.polar_infidelity_reduction > 0.35
    assert rep.polar_cptp_err < 1e-12
    assert rep.bosonic_kl_after < 0.01
    assert rep.bosonic_f_ent_after > 0.9995
    assert rep.bosonic_stiefel_err < 1e-12
    assert rep.bosonic_cptp_err < 1e-12

    # Component 2: Zero-Forgetting 4-Task Overparameterized SU(8) QCL (P=99 > 63)
    assert rep.su8_n_params == 99.0
    assert rep.su8_hybrid_qfish_acc >= 0.95
    assert rep.su8_hybrid_qfish_bwt >= -0.02
    assert rep.su8_hybrid_qfish_acc > rep.su8_diag_qewc_acc + 0.08
    assert rep.su8_hybrid_qfish_acc > rep.su8_naive_acc + 0.30
    assert rep.su8_full_qewc_acc > rep.su8_diag_qewc_acc + 0.08

    # Component 3: Closed-Loop Quantum SSL OOD Transfer & Active Learning
    assert rep.ssl_ood_pretrained_acc >= 0.95
    assert rep.ssl_ood_transfer_gain >= 0.20
    assert rep.active_final_acc > rep.random_final_acc + 0.04
    assert rep.active_queries_to_target < rep.random_queries_to_target

    # Component 4: Closed-Loop Unconditional CPTP QAM Readout & Subword SU(4) OOV
    assert rep.qam_cptp_err < 1e-12
    assert rep.qam_denoised_acc >= 0.95
    assert rep.qam_acc_gain >= 0.15
    assert rep.qam_denoised_fid > rep.qam_raw_fid + 0.50
    assert rep.subword_oov_acc >= 0.95
    assert rep.subword_order_dist > 0.30


def test_native_cpu_matches_numpy():
    from dataclasses import astuple

    pytest.importorskip("openqml.sim._cpu_kernels")
    native = qai.QuantumOmegaClosedLoop(backend="cpu")
    assert native.backend == "cpu"
    assert all(
        study.backend == "cpu"
        for study in (native.petz_kl, native.qcl_su8, native.ssl_active, native.qam_oov)
    )
    expected = qai.QuantumOmegaClosedLoop(backend="numpy").run_full_closedloop_benchmark(
        closedloop(), seed=21, readout=closedloop_readout(), **closedloop_studies()
    )
    actual = native.run_full_closedloop_benchmark(
        closedloop(), seed=21, readout=closedloop_readout(), **closedloop_studies()
    )
    np.testing.assert_allclose(astuple(actual), astuple(expected), atol=2e-8, rtol=0.0)


@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_rank_deficient_rectangular_petz_is_trace_preserving(backend):
    if backend == "cpu":
        pytest.importorskip("openqml.sim._cpu_kernels")
    # Isometry from C² into C⁵, so the recovery requires multiple Kraus
    # operators for the three orthogonal directions outside the image.
    channel = [np.eye(5, 2, dtype=np.complex128)]
    sigma = np.diag([1.0, 0.0])
    recovery = qai.AdaptiveMirroredPetzAndKLSeesaw.rotated_petz_kraus(
        channel, sigma, backend=backend
    )
    np.testing.assert_allclose(
        sum(r.conj().T @ r for r in recovery), np.eye(5), atol=1e-12, rtol=0.0
    )
    state = channel[0] @ sigma @ channel[0].conj().T
    np.testing.assert_allclose(
        sum(r @ state @ r.conj().T for r in recovery), sigma, atol=1e-12, rtol=0.0
    )


def test_automatic_backend_uses_numpy_on_portable_install(monkeypatch):
    from openqml import sim
    from openqml.errors import BackendError, ValidationError

    monkeypatch.setattr(sim, "_cpu_kernels", None, raising=False)
    assert qai.QuantumOmegaClosedLoop().backend == "numpy"
    with pytest.raises(BackendError, match="C99"):
        qai.QuantumOmegaClosedLoop(backend="cpu")
    with pytest.raises(ValidationError, match="backend"):
        qai.QuantumOmegaClosedLoop(backend="unsupported")


def test_scar_and_floquet_small_and_odd_systems():
    from openqml.errors import ValidationError

    scar = qai.PXPQuantumScarMemory(5, pbc=True)
    short = scar.simulate_neel_revivals(0.5, 2)
    if short.first_revival_time is not None or short.first_revival_fidelity is not None:
        pytest.fail("A revival must not be invented without an observed peak.")
    single = qai.PXPQuantumScarMemory(1, pbc=False).simulate_neel_revivals(0, 1)
    if not np.allclose(single.neel_fidelities, [1]):
        pytest.fail("Incorrect initial fidelity.")
    reservoir = qai.FloquetDTCReservoir(3)
    result = reservoir.evolve_subharmonic(np.zeros(3), 1)
    if result.feature_cycles != (1,) or result.features.shape != (5,):
        pytest.fail("Short Floquet readout was lost.")
    result = reservoir.evolve_subharmonic(np.zeros(3), 5, feature_stride=2)
    if result.feature_cycles != (2, 4, 5):
        pytest.fail("The feature sampling schedule is incorrect.")
    with pytest.raises(ValidationError, match="one finite angle"):
        reservoir.evolve_subharmonic(np.zeros(2), 1)


def test_dla_dimension_is_not_silently_truncated_and_is_scale_invariant():
    from openqml.errors import ResourceError

    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    z = np.diag([1, -1]).astype(np.complex128)
    if qai.compute_exact_dla_dim([1e-40 * x, 1e40 * z]) != 3:
        pytest.fail("A generator scale changed the Lie algebra rank.")
    with pytest.raises(ResourceError, match="DLA dimension"):
        qai.compute_exact_dla_dim([x, z], max_dim=2)
    if qai.compute_exact_dla_dim([x, z], max_dim=3) != 3:
        pytest.fail("An exact rank equal to the budget should succeed.")
    expected = np.kron(z, np.eye(2))
    if not np.array_equal(qai.z2_gauss_law_operators(1)[0], expected):
        pytest.fail("The repeated periodic link should cancel.")


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_bures_geodesic_endpoint_and_metric_normalization(rank_deficient):
    if rank_deficient:
        rho = np.diag([1.0, 0.0])
        sigma = np.diag([0.0, 1.0])
    else:
        rho = np.array([[0.7, 0.09j], [-0.09j, 0.3]])
        sigma = np.array([[0.3, 0.12], [0.12, 0.7]])
    np.testing.assert_allclose(qai.bures_wasserstein_geodesic(rho, sigma, 0).rho_t, rho, atol=2e-14)
    np.testing.assert_allclose(
        qai.bures_wasserstein_geodesic(rho, sigma, 1).rho_t, sigma, atol=2e-14
    )
    geo = qai.bures_wasserstein_geodesic(rho, sigma, 0.4)
    delta = 1e-6
    before = qai.bures_wasserstein_geodesic(rho, sigma, 0.4 - delta)
    after = qai.bures_wasserstein_geodesic(rho, sigma, 0.4 + delta)
    np.testing.assert_allclose(
        geo.tangent_velocity, (after.rho_t - before.rho_t) / (2 * delta), atol=2e-9
    )
    from openqml.quantumai._density_metrics import bures_distance

    assert geo.bures_distance_endpoints == pytest.approx(bures_distance(rho, sigma), abs=1e-13)
    assert geo.bures_path_length == pytest.approx(2 * np.arcsin(geo.bures_distance_endpoints / 2))
    if not rank_deficient:
        sld = qai.compute_sld_qfim_and_uhlmann(geo.rho_t, geo.tangent_velocity[None])
        assert geo.bures_velocity_norm**2 == pytest.approx(sld.qfim[0, 0] / 4, rel=1e-12)
        assert qai.bures_metric_norm(geo.rho_t, geo.tangent_velocity) == pytest.approx(
            geo.bures_velocity_norm
        )
    else:
        assert geo.bures_path_length == pytest.approx(np.pi / 2)


def test_sld_retains_small_positive_eigenvalues_and_rejects_invalid_tangents():
    from openqml.errors import ValidationError

    rho = np.diag([1.0, 1e-20])
    derivative = np.diag([-1e-10, 1e-10])
    geometry = qai.compute_sld_qfim_and_uhlmann(rho, derivative[None])
    assert geometry.qfim[0, 0] == pytest.approx(1.0)
    assert qai.bures_metric_norm(rho, derivative) == pytest.approx(0.5)
    with pytest.raises(ValidationError, match="null-space"):
        qai.bures_metric_norm(np.diag([1.0, 0.0]), derivative)
    with pytest.raises(ValidationError, match="positive semidefinite"):
        qai.bures_wasserstein_geodesic(np.diag([1.1, -0.1]), np.eye(2) / 2, 0.5)
    with pytest.raises(ValidationError, match="Hermitian"):
        qai.compute_sld_qfim_and_uhlmann(rho, np.array([[[0, 1], [0, 0]]]))


def test_kerr_cat_truncation_and_exact_parity_sectors():
    from openqml.quantumai import BosonicKerrCatReservoirEngine

    small = BosonicKerrCatReservoirEngine(n_fock=5, kerr=1.0)
    large = BosonicKerrCatReservoirEngine(n_fock=20, kerr=1.0)
    for alpha in (0.0, 0.25, 1.5):
        even, odd, splitting, gap = small.extract_cat_manifold(alpha)
        np.testing.assert_allclose(even[1::2], 0.0)
        np.testing.assert_allclose(odd[::2], 0.0)
        np.testing.assert_allclose(np.linalg.norm(even), 1.0)
        np.testing.assert_allclose(np.linalg.norm(odd), 1.0)
        if not np.isfinite(splitting + gap):
            pytest.fail("Non-finite spectrum.")
        if large.coherent_tail_bound(alpha) > small.coherent_tail_bound(alpha):
            pytest.fail("Omitted norm bound must decrease with cutoff.")


def test_continuum_wider_logical_register_and_odd_metrology():
    """Run all stages with eight logical states and five physical sensor spins."""
    positive = np.linspace(0.38, 0.82, 8)
    template = _spectral_filter()
    gqsp = qai.QuantumSingularValueHolonomyEngine(
        spectrum=np.r_[-positive[::-1], positive],
        coefficients=template.coefficients,
        evolution_time=template.evolution_time,
        effective_basis=np.eye(16)[:, :8],
    )
    floquet = qai.FloquetHoneycombDynamicalQECEngine(
        [
            [(0, 1), (2, 3), (4, 5), (6, 7)],
            [(1, 2), (3, 4), (5, 6), (7, 0)],
            [(0, 4), (1, 5), (2, 6), (3, 7)],
        ],
        x_site=0,
        z_site=2,
    )
    kerr_cat = qai.BosonicKerrCatReservoirEngine(n_fock=30, kerr=1.0)
    stimulus = [0.72, -0.45, 0.88, 0.31, -0.62, 0.54, 0.19, -0.77]
    sovereign = qai.SovereignQuantumContinuum(
        omega=_omega(),
        gqsp=gqsp,
        floquet=floquet,
        kerr_cat=kerr_cat,
        alpha_low=1.0,
        alpha_high=2.0,
        prior_mix=0.15,
    ).deliberate(stimulus, initial_state=np.eye(8)[-1], damping_gamma=0.0)
    assert len(sovereign.unified_born_probabilities) == 8
    assert sum(sovereign.unified_born_probabilities) == pytest.approx(1.0)
    assert sovereign.deep_coupling.switch_p_minus_abs_err < 1e-12
    embedding = np.eye(8)[:, ::-1]
    hyper = qai.HyperCoupledQuantumContinuum(
        alpha=2.0,
        drive_strength=0.05,
        battery=qai.QuantumBatterySuperabsorptionEngine(n_qubits=4, omega=1.0, g=1.0),
        chaos=_chaos(),
        scar=_scar(),
        metrology=qai.QuantumMetrologyHeisenbergEngine(n_spins=5),
        gqsp=gqsp,
        floquet=floquet,
        kerr_cat=kerr_cat,
        spectral_embedding=embedding,
    ).run_continuum(
        stimulus,
        seed=7,
        theta_act=0.1,
        recovery_mix=0.15,
        fault_probability=0.0,
        photon_loss=0.02,
        t_max=20,
        n_steps=101,
        dephasing_gamma=0.2,
        damping_gamma=0.0,
    )
    assert len(hyper.born_probabilities) == 8
    assert sum(hyper.born_probabilities) == pytest.approx(1.0)
    assert hyper.all_couplings_verified
    assert hyper.heisenberg_qfi == pytest.approx(25.0)


def test_native_token_rotation_plan_does_not_retain_raw_text():
    from openqml.compute import ComputePolicy, compute_context
    from openqml.quantumai.native_quantumai import _token_gate_spec

    unit = "多语言 test token: γ"
    with compute_context(policy=ComputePolicy(cache_bytes=16384)) as kernel:
        first = _token_gate_spec(unit, 12)
        assert _token_gate_spec(unit, 12) is first
        assert kernel.cache_info()["entries"] == 1
        assert unit not in repr(tuple(kernel._plans.values))
        with compute_context(policy=ComputePolicy(cache_bytes=0)) as disabled:
            second = _token_gate_spec(unit, 12)
            assert second == first and second is not first
            assert disabled.cache_info()["entries"] == 0
