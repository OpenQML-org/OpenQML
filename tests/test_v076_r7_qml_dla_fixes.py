"""Regression tests for Round-7 QML Sequence, Generative, and DLA fixes (v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.dla import compute_dla, extract_circuit_generators
from openqml.qml import sequence
from openqml.qml.generative import MPSBornMachine, born_nll, born_probabilities
from openqml.qml.sequence import HamiltonianSSMPlan, UnitarySpectralSSMLayer


# ---------------------------------------------------------------------------
# Defect 1: HamiltonianSSMPlan.spectral_radius_bound under Cayley mode
# ---------------------------------------------------------------------------
def _exact_cayley_sr(plan: HamiltonianSSMPlan, x: np.ndarray, params) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    bsz, seq_len, _ = arr.shape
    delta = np.log1p(np.exp(arr @ params.w_delta + params.b_delta))
    omega = arr @ params.w_omega + params.b_omega
    gamma = np.log1p(np.exp(arr @ params.w_gamma + params.b_gamma)) + plan.damping_floor
    eye = np.eye(plan.d_state, dtype=np.complex128)
    h_base = (
        np.zeros((plan.d_state, plan.d_state), dtype=np.complex128)
        if params.h_coupling is None
        else 0.5 * (params.h_coupling + params.h_coupling.conj().T)
    )
    max_sr = 0.0
    for t in range(seq_len):
        for b in range(bsz):
            dt = float(np.mean(delta[b, t, :]))
            gen = 1.0j * (h_base + np.diag(omega[b, t])) + np.diag(gamma[b, t])
            a_bar = np.linalg.solve(eye + 0.5 * dt * gen, eye - 0.5 * dt * gen)
            sr = float(np.max(np.abs(np.linalg.eigvals(a_bar))))
            max_sr = max(max_sr, sr)
    return max_sr


@pytest.mark.parametrize("shape", [(6, 4), (2, 5, 4)])
def test_hamiltonian_ssm_cayley_spectral_radius_bound_matches_exact(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    plan = HamiltonianSSMPlan(d_model=4, d_state=5, discretization="cayley", damping_floor=1e-3)
    params = plan.init_params(seed=7)
    x = rng.normal(0.0, 2.0, size=shape)

    bound = plan.spectral_radius_bound(x, params)
    actual_sr = _exact_cayley_sr(plan, x, params)

    assert 0.0 < bound < 1.0
    assert bound >= actual_sr - 1e-12
    assert math.isclose(bound, actual_sr, rel_tol=1e-12, abs_tol=1e-12)


def test_hamiltonian_ssm_cayley_bound_not_violated_by_large_omega() -> None:
    """
    Large oscillation frequency makes Cayley |lambda| > exp(-dt*gamma); bound must stay >=
    actual_sr.
    """
    rng = np.random.default_rng(123)
    plan = HamiltonianSSMPlan(d_model=3, d_state=4, discretization="cayley", damping_floor=1e-4)
    base = plan.init_params(seed=3)
    params = sequence.HamiltonianSSMParams(
        w_delta=base.w_delta,
        b_delta=np.full(4, 1.5),
        w_omega=base.w_omega * 10.0,
        b_omega=np.linspace(5.0, 15.0, 4),
        w_gamma=base.w_gamma,
        b_gamma=np.full(4, 0.5),
        w_b=base.w_b,
        w_c=base.w_c,
        d_skip=base.d_skip,
        h_coupling=base.h_coupling * 8.0,
    )
    x = rng.normal(0.0, 1.0, size=(2, 4, 3))
    bound = plan.spectral_radius_bound(x, params)
    actual_sr = _exact_cayley_sr(plan, x, params)
    assert bound >= actual_sr - 1e-12
    assert bound < 1.0


def test_hamiltonian_ssm_zoh_spectral_radius_bound_unchanged() -> None:
    rng = np.random.default_rng(9)
    plan = HamiltonianSSMPlan(d_model=3, d_state=4, discretization="zoh_diag", damping_floor=1e-3)
    params = plan.init_params(seed=1)
    x = rng.normal(size=(5, 3))
    bound = plan.spectral_radius_bound(x, params)
    assert 0.0 < bound < 1.0


# ---------------------------------------------------------------------------
# Defect 2: UnitarySpectralSSMLayer dt/damping validation & __all__ export
# ---------------------------------------------------------------------------
def test_unitary_spectral_ssm_exported_in_all() -> None:
    assert "UnitarySpectralSSMLayer" in sequence.__all__


@pytest.mark.parametrize(
    "bad_dt",
    [float("nan"), float("inf"), float("-inf"), 0.0, -0.1, True, False, np.bool_(True), 1.0 + 0.0j],
)
def test_unitary_spectral_ssm_rejects_invalid_dt(bad_dt) -> None:
    with pytest.raises(ValidationError):
        UnitarySpectralSSMLayer(state_dim=4, input_dim=2, output_dim=2, dt=bad_dt)


@pytest.mark.parametrize(
    "bad_damping",
    [float("nan"), float("inf"), float("-inf"), -1e-6, True, False, np.bool_(False), 0.5 + 0.0j],
)
def test_unitary_spectral_ssm_rejects_invalid_damping(bad_damping) -> None:
    with pytest.raises(ValidationError):
        UnitarySpectralSSMLayer(state_dim=4, input_dim=2, output_dim=2, dt=0.1, damping=bad_damping)


def test_unitary_spectral_ssm_accepts_valid_dt_and_damping() -> None:
    layer = UnitarySpectralSSMLayer(state_dim=4, input_dim=2, output_dim=2, dt=0.2, damping=0.05)
    assert layer.spectral_radius_error() < 1e-14


# ---------------------------------------------------------------------------
# Defect 3: born_probabilities moment range & non-negativity validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_moments",
    [
        np.array([1.5]),
        np.array([-1.2]),
        np.array([0.0, 2.0, 0.0]),
        np.array([float("nan")]),
        np.array([float("inf")]),
        np.array([float("-inf")]),
        # Individual moments in [-1, 1], but inconsistent: (1 - 0.9 - 0.9 - 0.9)/4 = -0.425 < 0
        np.array([0.9, 0.9, -0.9]),
        np.array([-0.8, -0.8, -0.8]),
    ],
)
@pytest.mark.parametrize("depol", [0.0, 0.01])
def test_born_probabilities_rejects_invalid_or_inconsistent_moments(
    bad_moments: np.ndarray, depol: float
) -> None:
    with pytest.raises(ValidationError):
        born_probabilities(bad_moments, depolarization=depol)


def test_born_probabilities_clips_tiny_underflow_and_preserves_valid_moments() -> None:
    # Pure |00> has moments [1, 1, 1]; tiny numerical underflow -1e-15 clips to 0.0
    moments = np.array([1.0, 1.0, 1.0 - 1e-15], dtype=np.float64)
    probs = born_probabilities(moments, depolarization=0.0)
    assert np.all(probs >= 0.0)
    assert math.isclose(float(np.sum(probs)), 1.0, abs_tol=1e-12)


def test_born_probabilities_torch_rejects_inconsistent_moments() -> None:
    torch = pytest.importorskip("torch")
    bad = torch.tensor([0.9, 0.9, -0.9], dtype=torch.float64)
    with pytest.raises(ValidationError):
        born_probabilities(bad, backend="torch", depolarization=0.0)


# ---------------------------------------------------------------------------
# Defect 4: born_nll rejects unnormalized probability distributions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_probs",
    [
        np.array([0.9, 0.9]),
        np.array([0.2, 0.2]),
        np.array([[0.5, 0.5], [0.8, 0.8]]),
        np.array([[0.3, 0.3, 0.3]]),
    ],
)
def test_born_nll_rejects_unnormalized_probabilities(bad_probs: np.ndarray) -> None:
    targets = np.zeros(bad_probs.shape[:-1], dtype=np.int64)
    with pytest.raises(ValidationError):
        born_nll(bad_probs, targets)


def test_born_nll_ignores_unnormalized_masked_rows_and_accepts_valid() -> None:
    probs = np.array([[0.25, 0.75], [0.9, 0.9]], dtype=np.float64)
    targets = np.array([1, 0], dtype=np.int64)
    mask = np.array([True, False])
    loss = born_nll(probs, targets, mask=mask, reduction="mean")
    assert math.isclose(float(loss), -math.log(0.75), rel_tol=1e-12)


def test_born_nll_torch_rejects_unnormalized_probabilities() -> None:
    torch = pytest.importorskip("torch")
    probs = torch.tensor([[0.9, 0.9], [0.5, 0.5]], dtype=torch.float64)
    targets = torch.tensor([0, 1], dtype=torch.long)
    with pytest.raises(ValidationError):
        born_nll(probs, targets, backend="torch")


# ---------------------------------------------------------------------------
# Defect 5: MPSBornMachine cutoff & _amplitudes binary sample validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_cutoff",
    [float("nan"), float("inf"), float("-inf"), -1e-6, True, False, np.bool_(True), 1.0 + 0.0j],
)
def test_mps_born_machine_rejects_invalid_cutoff(bad_cutoff) -> None:
    with pytest.raises(ValidationError):
        MPSBornMachine(num_qubits=3, bond_dim=4, cutoff=bad_cutoff)


@pytest.mark.parametrize(
    "bad_samples",
    [
        np.array([[-1, 0, 1]], dtype=np.int64),
        np.array([[0, 2, 1]], dtype=np.int64),
        np.array([0, -1, 1], dtype=np.int64),
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[0.5, 0.0, 1.0]], dtype=np.float64),
        np.array([[float("nan"), 0.0, 1.0]], dtype=np.float64),
        np.array([[True, False, True]], dtype=bool),
        np.zeros((0, 3), dtype=np.int64),
        np.array([[0, 1]], dtype=np.int64),
    ],
)
def test_mps_born_machine_log_prob_and_nll_reject_nonbinary_samples(
    bad_samples: np.ndarray,
) -> None:
    bm = MPSBornMachine(num_qubits=3, bond_dim=4, cutoff=1e-10, seed=0)
    with pytest.raises(ValidationError):
        bm.log_prob(bad_samples)
    with pytest.raises(ValidationError):
        bm.nll(bad_samples)


def test_mps_born_machine_valid_zero_cutoff_and_binary_samples() -> None:
    bm = MPSBornMachine(num_qubits=3, bond_dim=4, cutoff=0.0, seed=1)
    single = np.array([0, 1, 0], dtype=np.int64)
    batch = np.array([[0, 1, 0], [1, 1, 1]], dtype=np.int64)
    lp_single = bm.log_prob(single)
    lp_batch = bm.log_prob(batch)
    assert lp_single.shape == (1,)
    assert lp_batch.shape == (2,)
    assert math.isclose(float(lp_single[0]), float(lp_batch[0]), rel_tol=1e-12)
    assert math.isfinite(bm.nll(batch))


# ---------------------------------------------------------------------------
# Defect 6: DLAReport.state_g_purity and variance_bound validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_state",
    [
        np.array([0.0, 0.0], dtype=np.complex128),  # zero norm
        np.array([2.0, 0.0], dtype=np.complex128),  # unnormalized (> 1)
        np.array([0.5, 0.0], dtype=np.complex128),  # unnormalized (< 1)
        np.array([1.0, 1.0], dtype=np.complex128),  # norm sqrt(2)
        np.array([float("nan"), 0.0], dtype=np.complex128),  # non-finite
        np.array([float("inf"), 0.0], dtype=np.complex128),  # non-finite
        np.array([[0.5, 1.0], [0.0, 0.5]], dtype=np.complex128),  # non-Hermitian
        np.array([[0.8, 0.0], [0.0, 0.8]], dtype=np.complex128),  # trace != 1
        np.array([[0.2, 0.0], [0.0, 0.2]], dtype=np.complex128),  # trace != 1
        np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128),  # not PSD
        np.array([[float("nan"), 0.0], [0.0, 1.0]], dtype=np.complex128),  # non-finite rho
    ],
)
def test_dla_report_rejects_invalid_state_and_density(bad_state: np.ndarray) -> None:
    report = compute_dla(["X", "Z"], num_qubits=1)
    with pytest.raises(ValidationError):
        report.state_g_purity(bad_state)
    with pytest.raises(ValidationError):
        report.variance_bound("Z", state=bad_state)

    # Also verify empty-DLA (dim == 0) still validates state in variance_bound
    empty_report = compute_dla([], num_qubits=1)
    with pytest.raises(ValidationError):
        empty_report.variance_bound("Z", state=bad_state)


def test_dla_report_accepts_valid_pure_and_mixed_states() -> None:
    report = compute_dla(["X", "Z"], num_qubits=1)
    assert report.dim == 3  # su(2)
    psi = np.array([1.0 / math.sqrt(2.0), 1.0j / math.sqrt(2.0)], dtype=np.complex128)
    rho_pure = np.outer(psi, psi.conj())
    rho_mixed = 0.5 * np.eye(2, dtype=np.complex128)

    p_psi = report.state_g_purity(psi)
    p_rho = report.state_g_purity(rho_pure)
    p_mixed = report.state_g_purity(rho_mixed)

    assert math.isclose(p_psi, p_rho, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(p_psi, 0.5, abs_tol=1e-12)  # Tr((rho - I/2)^2) = 1 - 1/2 = 0.5
    assert math.isclose(p_mixed, 0.0, abs_tol=1e-12)
    assert report.variance_bound("Z", state=psi) > 0.0
    assert math.isclose(report.variance_bound("Z", state=rho_mixed), 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Defect 7: extract_circuit_generators supports unitary & rejects unsupported ops
# ---------------------------------------------------------------------------
def test_extract_circuit_generators_handles_single_and_two_qubit_unitaries() -> None:
    # 1-qubit U = exp(-i * 0.6 * X) and V = exp(-i * 0.4 * Z) -> su(2) (dim = 3)
    x_mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    z_mat = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    u_x = math.cos(0.6) * np.eye(2) - 1j * math.sin(0.6) * x_mat
    u_z = math.cos(0.4) * np.eye(2) - 1j * math.sin(0.4) * z_mat

    c1 = Circuit(1).unitary(u_x, 0).unitary(u_z, 0)
    gens1 = extract_circuit_generators(c1)
    assert len(gens1) == 2
    rep1 = compute_dla(c1)
    assert rep1.dim == 3 and rep1.is_full_su

    # 2-qubit U = exp(-i * 0.5 * (X \otimes Z)) applied to reversed qubits (1, 0) -> ZX
    xz = np.kron(x_mat, z_mat)
    u_xz = math.cos(0.5) * np.eye(4) - 1j * math.sin(0.5) * xz
    c2 = Circuit(2).unitary(u_xz, 1, 0)
    gens2 = extract_circuit_generators(c2)
    assert len(gens2) == 1
    terms = {t.paulis: float(np.real(t.coefficient)) for t in gens2[0].terms}
    assert set(terms.keys()) == {"ZX"}
    assert math.isclose(terms["ZX"], 0.5, abs_tol=1e-10)
    assert compute_dla(c2).dim == 1


def test_extract_circuit_generators_handles_degenerate_and_global_phase_unitaries() -> None:
    cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    c_cz = Circuit(2).unitary(cz, 0, 1)
    gens_cz = extract_circuit_generators(c_cz)
    assert len(gens_cz) == 1
    assert compute_dla(c_cz).dim == 1

    # Pure global phase e^{i * 0.7} I has zero traceless generator
    gphase = np.exp(0.7j) * np.eye(2, dtype=np.complex128)
    c_gp = Circuit(1).unitary(gphase, 0)
    assert extract_circuit_generators(c_gp) == []
    assert compute_dla(c_gp).dim == 0


def test_extract_circuit_generators_skips_barrier_and_id_and_rejects_unsupported_ops() -> None:
    c_ok = Circuit(2).id(0).rx(0.3, 0).barrier(0, 1).cz(0, 1)
    rep = compute_dla(c_ok)
    assert rep.dim > 0

    c_meas = Circuit(1, num_clbits=1).rx(0.3, 0).measure(0, 0)
    with pytest.raises(ValidationError):
        extract_circuit_generators(c_meas)

    c_reset = Circuit(1).rx(0.3, 0).reset(0)
    with pytest.raises(ValidationError):
        extract_circuit_generators(c_reset)

    c_noise = Circuit(1).rx(0.3, 0).depolarizing(0.05, 0)
    with pytest.raises(ValidationError):
        extract_circuit_generators(c_noise)
