"""Sparse readouts keep source diagnostics while routing the actual causal cone."""

import math

import pytest

from openqml import (
    Circuit,
    EngineKind,
    Parameter,
    PauliString,
    RouterConfig,
    SparseHamiltonian,
    SparsePauliString,
    UnifiedSimRouter,
    auto_simulate,
    inspect_circuit,
)
from openqml.errors import ValidationError
from openqml.sim.router import MemoryBudgetExceededError
from openqml.sim.trajectories import ChannelKind, ChannelSpec, NoiseModel


def test_sparse_inspection_tracks_touched_wires_without_float_overflow():
    n = 10**400
    circuit = Circuit(n).x(n - 1).cx(n - 1, 0).ccx(n - 1, 0, 2)
    h = SparseHamiltonian((SparsePauliString(n, {0: "Z"}, -2.5), SparsePauliString(n, (), 0.5)))
    source, profile = inspect_circuit(circuit, h)
    assert source is circuit
    assert (profile.n_qubits, profile.depth, profile.two_qubit_depth) == (n, 3, 2)
    assert (profile.two_qubit_bandwidth, profile.max_gate_arity) == (n - 1, 3)
    assert profile.observable_is_pauli and profile.observable_op_norm == 3.0
    assert all(not est.feasible for est in UnifiedSimRouter().estimate_all(profile).values())
    assert auto_simulate(circuit, h).value == pytest.approx(3.0)


@pytest.mark.parametrize(
    "engine",
    [
        EngineKind.FUSED_STATEVECTOR_C,
        EngineKind.EXTENDED_STABILIZER,
        EngineKind.HEISENBERG_PAULI_PROP,
        EngineKind.MPS_TENSOR_TRAIN,
    ],
)
def test_force_engine_on_compact_wires_preserves_source_profile(engine):
    n = 10**24
    circuit = Circuit(n).ry(0.57, n - 1).cx(n - 1, 1).rx(0.2, 3).t(3).h(3)
    z = SparsePauliString(n, {1: "Z"})
    zz = SparsePauliString(n, {1: "Z", n - 1: "Z"}, -0.25)
    cfg = RouterConfig(force_engine=engine, ext_stab_min_qubits=1)
    report = auto_simulate(circuit, (z, SparseHamiltonian((z, zz))), config=cfg)
    assert report.engine_used is engine
    assert report.value == pytest.approx((math.cos(0.57), math.cos(0.57) - 0.25))
    assert report.certified_error_bound == pytest.approx(0.0)
    diag = report.diagnostics
    assert (diag["n_qubits"], diag["depth"], diag["non_clifford_count"]) == (n, 3, 3)
    assert diag["two_qubit_bandwidth"] == n - 2
    assert (diag["simulated_qubits"], diag["simulated_depth"]) == (2, 2)
    assert (diag["simulated_non_clifford_count"], diag["simulated_two_qubit_bandwidth"]) == (1, 1)


def test_sparse_tableau_accepts_scalar_batch_and_mixed_observables():
    n = 10**24
    circuit = Circuit(n).ry(math.pi / 2, n - 1).cx(n - 1, 0)
    xx = SparsePauliString(n, {0: "X", n - 1: "X"})
    h = SparseHamiltonian((xx, SparsePauliString(n, (), -0.125)))
    report = auto_simulate(circuit, h)
    assert report.engine_used is EngineKind.CLIFFORD_TABLEAU
    assert report.value == 0.875
    assert auto_simulate(circuit, [h]).value == (0.875,)
    assert auto_simulate(circuit, SparsePauliString(n, (), -2)).value == -2
    mixed = (PauliString("IIZ"), SparsePauliString(3, {0: "X"}))
    assert auto_simulate(Circuit(3).h(0).x(2), mixed).value == (-1.0, 1.0)


def test_sparse_effects_and_noisy_trajectories_keep_original_coordinates():
    z = SparsePauliString(3, {2: "Z"})
    c = Circuit(3).x(2)
    reset = auto_simulate(c.reset(2), z)
    assert reset.value == 1.0
    assert reset.diagnostics["simulated_qubits"] == 3
    noise = NoiseModel(default_1q=(ChannelSpec(ChannelKind.DEPOLARIZING_1Q, 0.2),))
    config = RouterConfig(trajectory_samples=64, trajectory_seed=0)
    report = auto_simulate(c, z, noise_model=noise, config=config)
    dense = auto_simulate(c, PauliString("IIZ"), noise_model=noise, config=config)
    assert report.engine_used is EngineKind.QUANTUM_TRAJECTORY
    assert report.value == dense.value
    assert report.diagnostics["simulated_qubits"] == 3
    n = 10**24
    with pytest.raises(MemoryBudgetExceededError):
        auto_simulate(Circuit(n).x(2), SparsePauliString(n, {2: "Z"}), noise_model=noise)


def test_sparse_admission_and_bound_source_are_checked_before_reduction():
    n = 10**24
    z = SparsePauliString(n, {0: "Z"})
    with pytest.raises(ValidationError, match="bound circuit"):
        auto_simulate(Circuit(n).rx(Parameter("unused"), n - 1), z)
    with pytest.raises(ValidationError, match="width"):
        auto_simulate(Circuit(n), SparsePauliString(n - 1, {}))
    with pytest.raises(MemoryBudgetExceededError):
        auto_simulate(Circuit(n), z, config=RouterConfig(max_memory_mb=1e-6))
    with pytest.raises(ValidationError, match="not feasible"):
        auto_simulate(
            Circuit(n).rx(0.52, 0), z, config=RouterConfig(force_engine=EngineKind.CLIFFORD_TABLEAU)
        )


def test_sparse_batch_can_fit_mps_without_dense_word_expansion():
    n = 1024
    obs = tuple(SparsePauliString(n, {q: "Z"}) for q in range(n))
    circuit = Circuit(n).x(n - 1)
    with pytest.raises(MemoryBudgetExceededError, match="readouts"):
        auto_simulate(
            circuit,
            obs,
            config=RouterConfig(force_engine=EngineKind.CLIFFORD_TABLEAU, max_memory_mb=2),
        )
    report = auto_simulate(circuit, obs, config=RouterConfig(max_memory_mb=2, mps_max_bond_dim=2))
    assert report.engine_used in {EngineKind.MPS_TENSOR_TRAIN, EngineKind.HEISENBERG_PAULI_PROP}
    expected = (1.0,) * (n - 1) + (-1.0,)
    assert report.value == expected
    forced = auto_simulate(
        circuit,
        obs,
        config=RouterConfig(
            force_engine=EngineKind.MPS_TENSOR_TRAIN, max_memory_mb=2, mps_max_bond_dim=2
        ),
    )
    assert forced.engine_used is EngineKind.MPS_TENSOR_TRAIN
    assert forced.value == expected
