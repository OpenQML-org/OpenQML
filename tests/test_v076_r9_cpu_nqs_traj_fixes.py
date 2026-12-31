"""CPU regressions for variational states, trajectories, subspaces, and information metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.ir.parameters import Parameter
from openqml.sim.nqs_vmc import (
    ComplexRBMWavefunction,
    QuantumVMCSolver,
    exact_ground_state,
)
from openqml.sim.qinfo_bottleneck import _validate_density_matrix
from openqml.sim.subspace_sim import SymmetrySubspaceSimulator, _normalize_scalar_bindings
from openqml.sim.trajectories import (
    ChannelKind,
    ChannelSpec,
    NoiseModel,
    QuantumTrajectoryPlan,
    TrajectoryConfig,
    _apply_channel_nb,
    _compile_channel,
)


def _apply_compiled(states, channel, uniforms, eps=1e-15):
    columns = np.ascontiguousarray(states.T)
    evolved, _ = _apply_channel_nb(
        columns,
        np.empty_like(columns),
        np.empty(columns.shape, dtype=float),
        _compile_channel(channel, (0,)),
        uniforms,
        1,
        eps,
    )
    states[:] = evolved.T


# ---------------------------------------------------------------------------
# Defect 1: General Kraus sampling never selects zero-probability trailing op
# ---------------------------------------------------------------------------


def test_r9_d1_general_kraus_never_selects_trailing_zero_prob_op() -> None:
    """Exclude zero-probability Kraus operators even when the cumulative sum rounds down."""
    # 3-op Kraus channel on 1 qubit: K0 and K1 act on |0>, K2 acts only on |1>.
    # On |0>, probabilities are [1/3, 2/3, 0.0]; float64 cumsum can fall short of 1.0.
    k0 = np.array([[math.sqrt(1.0 / 3.0), 0.0], [0.0, 0.0]], dtype=np.complex128)
    k1 = np.array([[math.sqrt(2.0 / 3.0), 0.0], [0.0, 0.0]], dtype=np.complex128)
    k2 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    ch = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(k0, k1, k2))

    # Also test a 4-op channel whose exact probabilities [0.1, 0.2, 0.7, 0.0] have
    # float64 cumsum(probs)[2] = 0.9999999999999999 < 1.0 or exact boundary.
    m0 = np.array([[math.sqrt(0.1), 0.0], [0.0, 0.0]], dtype=np.complex128)
    m1 = np.array([[math.sqrt(0.2), 0.0], [0.0, 0.0]], dtype=np.complex128)
    m2 = np.array([[math.sqrt(0.7), 0.0], [0.0, 0.0]], dtype=np.complex128)
    m3 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    ch4 = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(m0, m1, m2, m3))

    u_edge = np.array([np.nextafter(1.0, 0.0), np.nextafter(1.0, 0.0)], dtype=np.float64)
    for channel in (ch, ch4):
        states = np.array([[1.0 + 0.0j, 0.0 + 0.0j], [1.0 + 0.0j, 0.0 + 0.0j]], dtype=np.complex128)
        _apply_compiled(states, channel, u_edge)
        norms = np.linalg.norm(states, axis=1)
        assert np.all(np.isfinite(states))
        assert np.allclose(norms, 1.0, atol=1e-12)
        assert np.allclose(np.abs(states[:, 0]), 1.0, atol=1e-12)

    # Also test non-unitary PHASE_DAMPING on |0> with u = nextafter(1.0, 0.0)
    pd = ChannelSpec(ChannelKind.PHASE_DAMPING, p=0.5, use_unitary_dephasing=False)
    states_pd = np.array([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=np.complex128)
    _apply_compiled(states_pd, pd, np.array([np.nextafter(1.0, 0.0)]))
    assert np.isclose(np.linalg.norm(states_pd[0]), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 2: AMPLITUDE_DAMPING at gamma = 1.0 under float64 norm drift
# ---------------------------------------------------------------------------


def test_r9_d2_amplitude_damping_gamma_one_norm_drift() -> None:
    """AMPLITUDE_DAMPING(p=1.0) on |1> with drifted norm must jump to |0> instead of collapsing."""
    circ = Circuit(1).x(0)
    ad = ChannelSpec(ChannelKind.AMPLITUDE_DAMPING, p=1.0)
    plan = QuantumTrajectoryPlan(
        circ, NoiseModel(default_1q=(ad,)), TrajectoryConfig(n_trajectories=8, seed=7)
    )

    # Slightly under-normalized |1> state with u = nextafter(1.0, 0.0) and u = 1.0
    states = np.array(
        [
            [0.0 + 0.0j, 1.0 - 1e-14 + 0.0j],
            [1e-9 + 0.0j, 1.0 - 1e-14 + 0.0j],  # p0_raw = 1e-18 <= norm_eps=1e-15
        ],
        dtype=np.complex128,
    )
    u = np.array([np.nextafter(1.0, 0.0), 1.0], dtype=np.float64)
    _apply_compiled(states, ad, u)

    assert np.all(np.isfinite(states))
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.abs(states[:, 0]), 1.0, atol=1e-12)
    assert np.allclose(np.abs(states[:, 1]), 0.0, atol=1e-12)

    # Pure |0> state must NOT jump when gamma = 1.0
    states_zero = np.array([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=np.complex128)
    _apply_compiled(states_zero, ad, np.array([0.0], dtype=np.float64))
    assert np.allclose(states_zero, [[1.0 + 0.0j, 0.0 + 0.0j]], atol=1e-12)

    # End-to-end run: X|0> = |1>, then AD(1.0) -> |0>, so <Z> == 1.0
    res = plan.run([PauliString("Z")])
    assert np.isclose(res.expectations[0], 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 3: ChannelSpec(CUSTOM_KRAUS) stores converted complex128 np.ndarrays
# ---------------------------------------------------------------------------


def test_r9_d3_custom_kraus_stores_converted_ndarrays_and_runs() -> None:
    """Accept lists of Kraus matrices and store them as complex128 arrays."""
    k0_list = [[1.0, 0.0], [0.0, 0.0]]
    k1_list = [[0.0, 0.0], [0.0, 1.0]]
    ch = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=[k0_list, k1_list])  # type: ignore[arg-type]

    assert isinstance(ch.kraus_ops, tuple)
    assert len(ch.kraus_ops) == 2
    for op in ch.kraus_ops:
        assert isinstance(op, np.ndarray)
        assert op.dtype == np.complex128
        assert op.flags["C_CONTIGUOUS"]

    circ = Circuit(1).h(0)
    plan = QuantumTrajectoryPlan(
        circ, NoiseModel(default_1q=(ch,)), TrajectoryConfig(n_trajectories=16, seed=11)
    )
    res = plan.run([PauliString("Z"), PauliString("X")])
    assert np.all(np.isfinite(res.expectations))


# ---------------------------------------------------------------------------
# Defect 4: nqs_vmc.py overflow in local_energy & non-finite guards in _compute_update
# ---------------------------------------------------------------------------


def test_r9_d4_nqs_vmc_large_weights_and_coeff_stays_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep energy estimates and updates finite for large RBM weights."""
    ham = Hamiltonian((PauliString("X", 1e8), PauliString("Z", -1e6)))
    wf = ComplexRBMWavefunction(num_qubits=1, alpha=2, seed=0)
    wf.set_parameters(np.array([600.0 + 0.1j, 0.0, 0.0, 500.0, -500.0], dtype=np.complex128))
    solver = QuantumVMCSolver(ham, wf, optimizer="sr", sampler="metropolis", seed=0)
    spins = np.array([[1.0], [-1.0]], dtype=np.float64)

    # Default path (C99 kernel if available, with automatic fallback on overflow)
    e_loc = solver.local_energy(spins)
    assert np.all(np.isfinite(e_loc))

    qgt, force, energy, variance = solver.compute_qgt_and_force(spins)
    assert np.isfinite(energy)
    assert np.isfinite(variance)
    assert np.all(np.isfinite(force))
    assert np.all(np.isfinite(qgt))
    upd = solver._compute_update(qgt, force, 1e-2)
    assert np.all(np.isfinite(upd))

    # Forced NumPy fallback path
    import openqml.sim as _sim_pkg

    if hasattr(_sim_pkg, "_cpu_kernels"):
        monkeypatch.setattr(
            _sim_pkg._cpu_kernels, "nqs_rbm_local_energy_batch", None, raising=False
        )
    e_loc_np = solver.local_energy(spins)
    assert np.all(np.isfinite(e_loc_np))


def test_r9_d4_compute_update_rejects_non_finite_force_or_qgt() -> None:
    """_compute_update must raise ValidationError on non-finite force, qgt, or f_scale."""
    ham = Hamiltonian((PauliString("Z", -1.0),))
    wf = ComplexRBMWavefunction(num_qubits=1, alpha=1, seed=0)
    solver = QuantumVMCSolver(ham, wf, optimizer="sr", sampler="exact", seed=0)
    p = wf.num_parameters
    eye = np.eye(p, dtype=np.complex128)

    # Zero force -> clean zero update
    zeros = np.zeros(p, dtype=np.complex128)
    assert np.allclose(solver._compute_update(eye, zeros, 1e-2), 0.0)

    # NaN / Inf in force
    bad_force_nan = np.zeros(p, dtype=np.complex128)
    bad_force_nan[0] = np.nan
    with pytest.raises(ValidationError):
        solver._compute_update(eye, bad_force_nan, 1e-2)

    bad_force_inf = np.zeros(p, dtype=np.complex128)
    bad_force_inf[0] = np.inf
    with pytest.raises(ValidationError):
        solver._compute_update(eye, bad_force_inf, 1e-2)

    # Finite components whose complex modulus overflows to inf
    overflow_force = np.zeros(p, dtype=np.complex128)
    overflow_force[0] = 1.5e308 + 1.5e308j
    with pytest.raises(ValidationError):
        solver._compute_update(eye, overflow_force, 1e-2)

    # NaN in QGT
    bad_qgt = eye.copy()
    bad_qgt[0, 0] = np.nan
    good_force = np.ones(p, dtype=np.complex128)
    with pytest.raises(ValidationError):
        solver._compute_update(bad_qgt, good_force, 1e-2)


# ---------------------------------------------------------------------------
# Defect 5: Degenerate ground-state fidelity via eigenspace projector
# ---------------------------------------------------------------------------


def test_r9_d5_degenerate_ground_state_fidelity_projector() -> None:
    """Measure fidelity against the full degenerate ground eigenspace."""
    # H = -Z_0 Z_1 has 2-fold degenerate ground state span{|00>, |11>} with E0 = -1.0
    ham = Hamiltonian((PauliString("ZZ", -1.0),))

    # Verify exact_ground_state signature/return is unchanged
    e0, psi0 = exact_ground_state(ham)
    assert math.isclose(e0, -1.0, abs_tol=1e-12)
    assert isinstance(psi0, np.ndarray) and psi0.shape == (4,)

    # Test both |00>-polarized and |11>-polarized RBMs
    for sign in (+1.0, -1.0):
        wf = ComplexRBMWavefunction(num_qubits=2, alpha=1, seed=0)
        # Set a = [sign*12, sign*12], b = 0, W = 0 -> pure |00> (+1) or pure |11> (-1)
        params = np.zeros(wf.num_parameters, dtype=np.complex128)
        params[0] = sign * 12.0
        params[1] = sign * 12.0
        wf.set_parameters(params)

        solver = QuantumVMCSolver(
            ham, wf, optimizer="sr", sampler="exact", learning_rate=0.01, seed=0
        )
        report = solver.solve(num_steps=1, exact_reference=True)
        assert report.exact_ground_energy is not None
        assert math.isclose(report.exact_ground_energy, -1.0, abs_tol=1e-12)
        assert report.ground_state_fidelity is not None
        assert math.isclose(report.ground_state_fidelity, 1.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# Defect 6: _normalize_scalar_bindings rejects complex NumPy scalars
# ---------------------------------------------------------------------------


def test_r9_d6_subspace_sim_rejects_complex_numpy_scalars() -> None:
    """_normalize_scalar_bindings must reject np.complex64, np.complex128, complex, and bool."""
    theta = Parameter("theta")
    circ = Circuit(2).rz(theta, 0)
    sim = SymmetrySubspaceSimulator()

    for bad_val in (
        np.complex64(0.5 + 1.0j),
        np.complex128(0.5 + 0.0j),
        0.5 + 1.0j,
        True,
        np.bool_(False),
    ):
        with pytest.raises(ValidationError):
            _normalize_scalar_bindings(circ, {"theta": bad_val})
        with pytest.raises(ValidationError):
            sim.simulate(circ, bindings={"theta": bad_val})

    # Real Python and NumPy scalars still succeed
    for good_val in (0, 0.25, np.int64(1), np.float32(0.5), np.float64(0.75)):
        res = _normalize_scalar_bindings(circ, {"theta": good_val})
        assert math.isclose(res["theta"], float(good_val), rel_tol=1e-6)


# ---------------------------------------------------------------------------
# Defect 7: _validate_density_matrix uses rtol=0.0 with _HERMITIAN_TOL = 1e-8
# ---------------------------------------------------------------------------


def test_r9_d7_validate_density_matrix_strict_hermitian_tol() -> None:
    """Enforce the Hermiticity tolerance on order-one matrix entries."""
    # Off-diagonal 0.5 + 1e-6j on both (0,1) and (1,0) -> |rho[0,1] - conj(rho[1,0])| = 2e-6 > 1e-8.
    # Previously bypassed np.allclose(atol=1e-8) because default rtol=1e-5 allowed up to 5e-6.
    non_herm = np.array(
        [[0.5, 0.5 + 1e-6j], [0.5 + 1e-6j, 0.5]],
        dtype=np.complex128,
    )
    with pytest.raises(ValidationError, match="Hermitian"):
        _validate_density_matrix(non_herm)

    # Violation below 1e-8 still passes
    valid_herm = np.array(
        [[0.5, 0.5 + 1e-10j], [0.5 - 1e-10j, 0.5]],
        dtype=np.complex128,
    )
    out = _validate_density_matrix(valid_herm)
    assert np.allclose(out, out.conj().T, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Defect 8: Input-validation gaps in trajectories.py
# ---------------------------------------------------------------------------


def test_r9_d8_trajectories_input_validation_gaps() -> None:
    """Validate Kraus dimensions, thermal types, noise channels, and observables."""
    # 8a: Non-power-of-two CUSTOM_KRAUS dimension (3x3)
    with pytest.raises(ValidationError):
        ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(np.eye(3, dtype=np.complex128),))

    # 8b: thermal_relaxation rejects bool and non-real numeric types
    for bad_args in (
        (True, 10.0, 10.0),
        (1.0, False, 10.0),
        (1.0, 10.0, np.bool_(True)),
        (1.0 + 0.0j, 10.0, 10.0),
        (1.0, np.complex128(10.0), 10.0),
        ("1.0", 10.0, 10.0),
    ):
        with pytest.raises(ValidationError):
            ChannelSpec.thermal_relaxation(*bad_args)  # type: ignore[arg-type]

    # Valid real numeric types work
    ad, pd = ChannelSpec.thermal_relaxation(np.float64(1.0), 50, np.float32(40.0))
    assert ad.kind is ChannelKind.AMPLITUDE_DAMPING
    assert pd.kind is ChannelKind.PHASE_DAMPING

    # 8c: NoiseModel validates default_1q, default_2q, and gate_overrides values
    valid_ch = ChannelSpec(ChannelKind.BIT_FLIP, p=0.01)
    with pytest.raises(ValidationError):
        NoiseModel(default_1q=("not_a_channel",))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NoiseModel(default_2q=(123,))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NoiseModel(default_1q=valid_ch)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NoiseModel(gate_overrides={"h": ("bad",)})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NoiseModel(gate_overrides={"h": valid_ch})  # type: ignore[arg-type]

    # Require a sequence of observables.
    circ = Circuit(1).h(0)
    plan = QuantumTrajectoryPlan(circ, NoiseModel(), TrajectoryConfig(n_trajectories=4, seed=1))
    for bad_obs in (
        "Z",
        b"Z",
        {"Z": 1.0},
        PauliString("Z"),
        Hamiltonian((PauliString("Z"),)),
        42,
        ["not_an_observable"],
    ):
        with pytest.raises(ValidationError):
            plan.run(bad_obs)  # type: ignore[arg-type]


def test_trajectory_defaults_for_arbitrary_gate_arity():
    from dataclasses import replace

    flip = ChannelSpec(ChannelKind.BIT_FLIP, p=1.0)
    noise = NoiseModel(default_by_arity={3: (flip,), 4: (flip,)})
    assert not noise.is_empty
    assert noise.channels_for("ccx", 3) == (flip,)
    assert noise.channels_for("unitary", 4) == (flip,)
    assert replace(noise, default_1q=(flip,)).channels_for("x", 1) == (flip,)
    assert NoiseModel(default_1q=(flip,), default_by_arity={1: ()}).is_empty
    assert (
        NoiseModel(default_by_arity={3: (flip,)}, gate_overrides={"CCX": ()}).channels_for("ccx", 3)
        == ()
    )
    plan = QuantumTrajectoryPlan(
        Circuit(3).ccx(0, 1, 2), noise, TrajectoryConfig(n_trajectories=4, seed=0)
    )
    np.testing.assert_allclose(plan.run([PauliString("ZZZ")]).expectations, [-1.0], atol=1e-12)
    with pytest.raises(ValidationError, match="gate arity"):
        NoiseModel(default_by_arity={0: (flip,)})


def test_trajectory_kraus_stack_is_validated_and_owned():
    original = np.eye(2, dtype=complex)[None, ...]
    channel = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=original)
    original[:] = 0
    np.testing.assert_array_equal(channel.kraus_ops[0], np.eye(2))
    assert not channel.kraus_ops[0].flags.writeable
    with pytest.raises(ValidationError, match="completeness"):
        ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(1.000001 * np.eye(2),))
    with pytest.raises(ValidationError, match="numeric array"):
        ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(np.eye(2).astype(str),))
    with pytest.raises(ValidationError, match="boolean"):
        ChannelSpec(ChannelKind.PHASE_DAMPING, p=0.2, use_unitary_dephasing="false")


def test_nqs_exact_workspace_depends_on_hidden_and_derivative_dimensions(monkeypatch):
    from openqml.errors import ResourceError
    from openqml.sim import nqs_vmc

    n = 8
    wf = ComplexRBMWavefunction(n, num_hidden=8, seed=3)
    ham = PauliString("Z" + "I" * (n - 1))
    solver = QuantumVMCSolver(ham, wf, max_memory_mb=1)
    assert np.isfinite(solver.exact_energy()).all()
    # The exact states fit; the log-derivative matrix and SR workspace do not.
    with pytest.raises(ResourceError, match="NQS exact"):
        solver.step()
    high_hidden = ComplexRBMWavefunction(n, num_hidden=200, seed=3)
    with pytest.raises(ResourceError, match="NQS dense statevector"):
        high_hidden.statevector(max_memory_mb=1)
    monkeypatch.setattr(
        nqs_vmc, "_all_spin_configurations", lambda *_: pytest.fail("eager enumeration")
    )
    sampled = QuantumVMCSolver(
        ham,
        wf,
        sampler="metropolis",
        optimizer="sgd",
        num_samples=8,
        num_chains=2,
        burn_in=0,
        max_memory_mb=1,
        seed=3,
    )
    assert sampled._all_spins is None
    report = sampled.solve(num_steps=1)
    assert report.exact_energy is None
    assert np.isfinite(report.energy)
