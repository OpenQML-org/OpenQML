"""Regression tests for Round-6 CPU Deep Simulator fixes (OpenQML v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml import Circuit, Hamiltonian, Parameter, PauliString
from openqml.errors import ValidationError
from openqml.sim._extended_stabilizer import ExtendedStabilizerPlan
from openqml.sim.dense import statevector
from openqml.sim.nqs_vmc import (
    ComplexRBMWavefunction,
    QuantumVMCSolver,
    hamiltonian_to_matrix,
    tfim_hamiltonian,
)
from openqml.sim.pauli_prop import PauliPropagationPlan
from openqml.sim.subspace_sim import CheckpointStatevectorSimulator, SubspaceSimConfig
from openqml.sim.trajectories import (
    ChannelKind,
    ChannelSpec,
    NoiseModel,
    QuantumTrajectoryPlan,
    TrajectoryConfig,
)

# ---------------------------------------------------------------------------
# Defect 1: Silent 50% variance underestimation under wavefunction underflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vb", [175.0, 200.0])
def test_nqs_vmc_exact_energy_and_step_underflow_variance(vb: float) -> None:
    """Exact VMC energy & variance must not drop underflowed states coupled by X/Y."""
    ham = tfim_hamiltonian(2, j_coupling=1.0, h_field=1.0)
    wf = ComplexRBMWavefunction(
        2,
        num_hidden=1,
        visible_bias=np.array([vb, vb], dtype=np.complex128),
        hidden_bias=np.zeros(1, dtype=np.complex128),
        weights=np.zeros((2, 1), dtype=np.complex128),
    )
    solver = QuantumVMCSolver(ham, wf, sampler="exact", optimizer="sr", learning_rate=0.01)

    e, var = solver.exact_energy()
    assert math.isclose(e, -1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(var, 2.0, rel_tol=0.0, abs_tol=1e-12)

    # Also verify direct compute_qgt_and_force with Born weights
    lp = wf.log_psi(solver._all_spins)
    log_p = 2.0 * lp.real
    w = np.exp(log_p - float(np.max(log_p)))
    w /= float(np.sum(w))
    qgt, force, e_q, var_q = solver.compute_qgt_and_force(solver._all_spins, weights=w)
    assert math.isclose(e_q, -1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(var_q, 2.0, rel_tol=0.0, abs_tol=1e-12)
    assert np.all(np.isfinite(qgt)) and np.all(np.isfinite(force))

    # And step()[:2] == (-1.0, 2.0)
    step_e, step_var, step_err, grad_norm, acc = solver.step()
    assert math.isclose(step_e, -1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(step_var, 2.0, rel_tol=0.0, abs_tol=1e-12)
    assert step_err == 0.0
    assert math.isfinite(grad_norm)
    assert acc is None


def test_nqs_vmc_exact_matches_dense_with_y_terms() -> None:
    """Sparse Pauli action on psi matches dense H|psi> including complex Y terms."""
    ham = Hamiltonian(
        (
            PauliString("ZZ", -0.8),
            PauliString("YY", 0.5),
            PauliString("XY", -0.4),
            PauliString("YI", 0.3),
        )
    )
    wf = ComplexRBMWavefunction(2, num_hidden=2, init_scale=0.3, seed=7)
    solver = QuantumVMCSolver(ham, wf, sampler="exact")
    e, var = solver.exact_energy()

    psi = wf.statevector()
    h_mat = hamiltonian_to_matrix(ham)
    h_psi = h_mat @ psi
    e_ref = float(np.vdot(psi, h_psi).real)
    var_ref = float(np.vdot(h_psi, h_psi).real - e_ref * e_ref)

    assert math.isclose(e, e_ref, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(var, var_ref, rel_tol=1e-12, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Defect 2: Exponential overflow to NaN in local_energy() and Metropolis step()
# ---------------------------------------------------------------------------


def test_nqs_vmc_local_energy_overflow_safe_c99_and_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """log_ratio.real > 700 must not overflow to NaN in C99 or NumPy fallback."""
    ham = tfim_hamiltonian(2, j_coupling=1.0, h_field=1.0)
    wf = ComplexRBMWavefunction(
        2,
        num_hidden=1,
        visible_bias=np.array([360.0, 360.0], dtype=np.complex128),
        hidden_bias=np.zeros(1, dtype=np.complex128),
        weights=np.zeros((2, 1), dtype=np.complex128),
    )
    solver = QuantumVMCSolver(
        ham, wf, sampler="metropolis", num_samples=16, burn_in=0, num_chains=4, seed=42
    )

    # C99 path (if available)
    e_c = solver.local_energy(np.array([-1.0, -1.0]))
    assert np.isfinite(e_c), f"C99 local_energy returned non-finite {e_c!r}"

    # NumPy fallback path
    import openqml.sim._cpu_kernels as _ck

    monkeypatch.setattr(_ck, "nqs_rbm_local_energy_batch", None, raising=False)
    e_np = solver.local_energy(np.array([-1.0, -1.0]))
    assert np.isfinite(e_np), f"NumPy local_energy returned non-finite {e_np!r}"
    assert np.allclose(e_c, e_np, rtol=1e-12, atol=0.0)


def test_nqs_vmc_metropolis_step_finite_under_extreme_bias() -> None:
    """Metropolis step() must remain completely finite even when log_ratio > 700."""
    ham = tfim_hamiltonian(2, j_coupling=1.0, h_field=1.0)
    wf = ComplexRBMWavefunction(
        2,
        num_hidden=1,
        visible_bias=np.array([360.0, 360.0], dtype=np.complex128),
        hidden_bias=np.zeros(1, dtype=np.complex128),
        weights=np.zeros((2, 1), dtype=np.complex128),
    )
    solver = QuantumVMCSolver(
        ham, wf, sampler="metropolis", num_samples=16, burn_in=0, num_chains=4, seed=11
    )
    e, var, err, grad_norm, acc = solver.step()
    assert math.isfinite(e)
    assert math.isfinite(var)
    assert math.isfinite(err)
    assert math.isfinite(grad_norm)
    assert acc is not None and 0.0 <= acc <= 1.0
    assert np.all(np.isfinite(wf.parameters))


# ---------------------------------------------------------------------------
# Defect 3: CheckpointStatevectorSimulator preserves complex64
# ---------------------------------------------------------------------------


def test_checkpoint_simulator_preserves_complex64() -> None:
    """CheckpointStatevectorSimulator must keep complex64 in statevector & adjoint VJP."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    circ = Circuit(3, global_phase=0.25).rx(theta, 0).ry(phi, 1).cx(0, 1).rz(theta, 2).cz(1, 2)

    cfg64 = SubspaceSimConfig(dtype="complex64", segments=2)
    cfg128 = SubspaceSimConfig(dtype="complex128", segments=2)
    sim64 = CheckpointStatevectorSimulator(cfg64)
    sim128 = CheckpointStatevectorSimulator(cfg128)

    bindings = {"theta": 0.4, "phi": 0.7}
    sv64 = sim64.statevector(circ, bindings)
    sv128 = sim128.statevector(circ, bindings)
    assert sv64.dtype == np.complex64
    assert sv128.dtype == np.complex128
    assert np.allclose(sv64, sv128, atol=1e-6)

    obs = PauliString("ZIZ")
    g64 = sim64.adjoint_vjp_checkpointed(circ, obs, bindings)
    g128 = sim128.adjoint_vjp_checkpointed(circ, obs, bindings)
    assert np.allclose(g64, g128, atol=1e-5)


# ---------------------------------------------------------------------------
# Defect 4: PauliPropagationPlan enforces w_max after Clifford gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gate_name", "obs_str"),
    [
        ("cx", "IZ"),  # CX^dag (I Z) CX = Z Z (weight 1 -> 2)
        ("cz", "XI"),  # CZ^dag (X I) CZ = X Z (weight 1 -> 2)
        ("cy", "IZ"),  # CY^dag (I Z) CY = Z Z (weight 1 -> 2)
        ("iswap", "XI"),  # iSWAP^dag (X I) iSWAP = Z Y (weight 1 -> 2)
    ],
)
def test_pauli_prop_w_max_truncates_after_weight_increasing_clifford(
    gate_name: str, obs_str: str
) -> None:
    """w_max truncation must trigger after Clifford gates that increase Pauli weight."""
    circ = getattr(Circuit(2), gate_name)(0, 1)
    obs = PauliString(obs_str)

    plan = PauliPropagationPlan(circ, obs, w_max=1, depolarizing_rate=0.0)
    res = plan.run()
    assert res.truncated_terms > 0
    assert res.final_terms == 0
    assert res.expectation == 0.0
    assert res.eps_trunc_hs >= 1.0 - 1e-12
    assert res.eps_trunc_op >= 1.0 - 1e-12


# ---------------------------------------------------------------------------
# Defect 5: NoiseModel.gate_overrides normalizes uppercase gate names
# ---------------------------------------------------------------------------


def test_noise_model_gate_overrides_case_normalization_and_collision() -> None:
    """NoiseModel.gate_overrides normalizes keys to lowercase and rejects collisions."""
    ch = ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.2)
    nm = NoiseModel(gate_overrides={"CX": (ch,), "Rz": (ChannelSpec(ChannelKind.BIT_FLIP, p=0.1),)})
    assert "cx" in nm.gate_overrides
    assert "rz" in nm.gate_overrides
    assert nm.channels_for("cx", 2) == (ch,)
    assert nm.channels_for("CX", 2) == (ch,)

    # Verify QuantumTrajectoryPlan actually applies the uppercase-specified override
    circ = Circuit(2).x(0).cx(0, 1)
    plan = QuantumTrajectoryPlan(
        circ,
        NoiseModel(gate_overrides={"CX": (ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.5),)}),
        TrajectoryConfig(n_trajectories=128, seed=42),
    )
    res = plan.run([PauliString("ZZ")])
    # Noiseless <ZZ> on |11> is +1.0; with p=0.5 2Q depolarizing it drops significantly below 1.0
    assert res.expectations[0] < 0.85

    # Case-insensitive collision must raise ValidationError
    with pytest.raises(ValidationError):
        NoiseModel(gate_overrides={"CX": (ch,), "cx": (ch,)})


# ---------------------------------------------------------------------------
# Defect 6: SubspaceSimConfig.segments respected by adjoint_vjp_checkpointed()
# ---------------------------------------------------------------------------


def test_subspace_sim_config_segments_used_by_adjoint_vjp() -> None:
    """Omitting segments uses config.segments; explicit None uses isqrt(num_ops)."""
    theta = Parameter("theta")
    circ = Circuit(2)
    for _ in range(9):
        circ = circ.rx(theta, 0).cx(0, 1)
    # 18 ops total
    obs = PauliString("ZZ")
    bindings = {"theta": 0.3}

    sim = CheckpointStatevectorSimulator(SubspaceSimConfig(segments=7))
    g_cfg = sim.adjoint_vjp_checkpointed(circ, obs, bindings)
    assert sim.last_num_checkpoints == 7

    g_auto = sim.adjoint_vjp_checkpointed(circ, obs, bindings, segments=None)
    assert sim.last_num_checkpoints == math.isqrt(18)  # 4
    assert np.allclose(g_cfg, g_auto, atol=1e-12)

    g_explicit = sim.adjoint_vjp_checkpointed(circ, obs, bindings, segments=3)
    assert sim.last_num_checkpoints == 3
    assert np.allclose(g_cfg, g_explicit, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 7: Continuous amplitude() phase across n <= 16 vs n > 16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "gp", "prefixes"),
    [
        (lambda c: c.x(0).z(0), 0.0, ("0", "1")),
        (lambda c: c.y(0), 0.0, ("0", "1")),
        (lambda c: c.sx(0), 0.0, ("0", "1")),
        (lambda c: c.rx(2.0 * math.pi, 0), 0.0, ("0", "1")),
        (lambda c: c.rz(2.0 * math.pi, 0), 0.0, ("0", "1")),
        (lambda c: c.ry(2.0 * math.pi, 0), 0.0, ("0", "1")),
        (lambda c: c.rzz(2.0 * math.pi, 0, 1), 0.0, ("00", "11")),
        (lambda c: c.h(0), 1.23, ("0", "1")),
        (
            lambda c: c.h(0).t(0).cx(0, 1).y(1).rx(math.pi, 0).rz(0.5 * math.pi, 1),
            -0.45,
            ("00", "01", "10", "11"),
        ),
    ],
)
def test_extended_stabilizer_amplitude_phase_continuity_16_vs_17(
    build, gp: float, prefixes: tuple[str, ...]
) -> None:
    """amplitude() must have identical complex phase across the n=16 / n=17 boundary."""
    c16 = build(Circuit(16, global_phase=gp))
    c17 = build(Circuit(17, global_phase=gp))
    p16 = ExtendedStabilizerPlan.compile(c16)
    p17 = ExtendedStabilizerPlan.compile(c17)

    for pref in prefixes:
        b16 = pref + "0" * (16 - len(pref))
        b17 = pref + "0" * (17 - len(pref))
        a16 = p16.amplitude(b16)
        a17 = p17.amplitude(b17)
        assert abs(a16 - a17) < 1e-12, f"Phase mismatch for {pref}: n=16 {a16} vs n=17 {a17}"


def test_extended_stabilizer_ch_form_matches_dense_all_cliffords_and_rotations() -> None:
    """CH-form path matches dense statevector to 1e-11 on random Clifford+non-Clifford circuits."""
    rng = np.random.default_rng(2026)
    n = 4
    for _ in range(25):
        c = Circuit(n, global_phase=float(rng.uniform(-math.pi, math.pi)))
        for _ in range(10):
            gate = str(
                rng.choice(
                    [
                        "h",
                        "s",
                        "sdg",
                        "x",
                        "y",
                        "z",
                        "sx",
                        "sxdg",
                        "cx",
                        "cy",
                        "cz",
                        "swap",
                        "iswap",
                        "rx",
                        "ry",
                        "rz",
                        "p",
                    ]
                )
            )
            q0 = int(rng.integers(0, n))
            q1 = int((q0 + rng.integers(1, n)) % n)
            if gate in {"h", "s", "sdg", "x", "y", "z", "sx", "sxdg"}:
                c = getattr(c, gate)(q0)
            elif gate in {"cx", "cy", "cz", "swap", "iswap"}:
                c = getattr(c, gate)(q0, q1)
            else:
                k = int(rng.integers(-4, 9))
                c = getattr(c, gate)(k * 0.5 * math.pi, q0)
        c = c.t(int(rng.integers(0, n)))
        c = c.rz(float(rng.uniform(0.1, 1.2)), int(rng.integers(0, n)))

        sv = statevector(c)
        plan = ExtendedStabilizerPlan.compile(c, max_non_clifford=8)
        for idx in range(1 << n):
            bits = format(idx, f"0{n}b")
            assert abs(plan._amplitude_via_commuted_paulis(bits) - complex(sv[idx])) < 1e-11


# ---------------------------------------------------------------------------
# Defect 8: Input validation in TrajectoryConfig and ChannelSpec
# ---------------------------------------------------------------------------


def test_channel_spec_and_trajectory_config_validation() -> None:
    """Reject bools for numeric fields, validate seed >= 0 or None, and require bool antithetic."""
    # ChannelSpec.p rejects bool
    with pytest.raises(ValidationError):
        ChannelSpec(ChannelKind.BIT_FLIP, p=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ChannelSpec(ChannelKind.DEPOLARIZING_1Q, p=False)  # type: ignore[arg-type]

    # TrajectoryConfig rejects bools for seed, renorm_interval, delta, max_memory_mb, norm_eps
    with pytest.raises(ValidationError):
        TrajectoryConfig(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(seed=-1)
    with pytest.raises(ValidationError):
        TrajectoryConfig(seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(renorm_interval=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(renorm_interval=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(antithetic=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(antithetic="true")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(delta=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(max_memory_mb=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrajectoryConfig(norm_eps=True)  # type: ignore[arg-type]

    # seed=None is valid and executes cleanly
    cfg_none = TrajectoryConfig(n_trajectories=8, seed=None, antithetic=True)
    assert cfg_none.seed is None
    circ = Circuit(1).h(0)
    res = QuantumTrajectoryPlan(circ, NoiseModel(), cfg_none).run([PauliString("Z")])
    assert res.seed is None
    assert math.isfinite(float(res.expectations[0]))
