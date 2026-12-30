"""Resource-driven routing and minimum-dimension regression coverage."""

import numpy as np
import pytest

from openqml.finance import quantum_risk as qr
from openqml.interop.tensor_equiv import CircuitEquivalenceChecker
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.sim.trajectories import QuantumTrajectoryPlan, TrajectoryConfig, _CompiledObservables


def test_trajectory_policy_budget_and_partial_batch():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.errors import ResourceError

    circ = Circuit(7).h(0).cx(0, 6)
    obs = [PauliString("XIIIIIX"), PauliString("ZIIIIIZ")]
    cfg = TrajectoryConfig(n_trajectories=7, antithetic=False, seed=41, max_batch_size=7)
    ref = QuantumTrajectoryPlan(circ, None, cfg).run(obs)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.08)):
        plan = QuantumTrajectoryPlan(circ, None, cfg)
        actual = plan.run(obs)
        assert 1 < plan.batch_size < 7
        np.testing.assert_allclose(actual.expectations, ref.expectations, atol=1e-12)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.005)):
        with pytest.raises(ResourceError):
            QuantumTrajectoryPlan(circ, None, cfg)
    dense = _CompiledObservables(tuple(obs), 7, table_budget_bytes=100_000)
    tiled = _CompiledObservables(tuple(obs), 7, table_budget_bytes=0)
    assert dense.table_bytes > 0 and tiled.table_bytes == 0
    rng = np.random.default_rng(55)
    states = rng.normal(size=(128, 3)) + 1j * rng.normal(size=(128, 3))
    states /= np.linalg.norm(states, axis=0)
    p = np.empty(states.shape)
    np.testing.assert_allclose(
        dense.evaluate_nb(states, p), tiled.evaluate_nb(states, p), atol=1e-12
    )


def test_equivalence_routing_uses_work_and_memory_limits():
    from openqml.errors import ResourceError

    original = Circuit(3).rzz(0.37, 0, 1).rzz(0.21, 1, 2)
    equivalent = Circuit(3).cx(0, 1).rz(0.37, 1).cx(0, 1).cx(1, 2).rz(0.21, 2).cx(1, 2)
    dense = CircuitEquivalenceChecker(seed=19).check_unitary_equivalence(original, equivalent)
    probe = CircuitEquivalenceChecker(
        seed=19, max_dense_work=1, n_probes=3
    ).check_unitary_equivalence(original, equivalent)
    assert dense.equivalent and probe.equivalent
    assert dense.details["method"] == "dense_miter"
    assert probe.details["method"] == "randomized_probe"
    # A restricted memory budget disables dense/probe allocation but does
    # not turn a failed numerical admission into a proof.
    with pytest.raises(ResourceError):
        CircuitEquivalenceChecker(
            max_memory_mb=0.0001, max_dense_work=1, n_probes=3
        ).check_unitary_equivalence(original, equivalent)


def test_pauli_readout_tables_are_memory_budgeted():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.execution import _compile_pauli_readouts, _readout_table_bytes

    # Above the previous 13-wire cutoff a small readout table is affordable.
    words = ("Z" + "I" * 13, "XX" + "I" * 12)
    with compute_context(policy=ComputePolicy(cache_bytes=4 * 2**20)):
        compiled = _compile_pauli_readouts(14, words)
        assert compiled.w_diag is not None
        assert _readout_table_bytes(compiled) > 0
    with compute_context(policy=ComputePolicy(cache_bytes=0)):
        compiled = _compile_pauli_readouts(14, words)
        assert _readout_table_bytes(compiled) == 0


def test_regime_allocator_variable_history_and_asset_count():
    from openqml.errors import ValidationError

    alloc = qr.QuantumRegimeKellyAllocator(
        num_regimes=1,
        kelly_fraction=0.5,
        cvar_alpha=0.95,
        cvar_penalty=0.2,
        max_em_iters=3,
        max_opt_iters=3,
    )
    result = alloc.allocate(np.array([[0.01], [-0.02], [0.03]]))
    np.testing.assert_allclose(result.weights, [1.0])
    assert result.num_regimes == 1
    with pytest.raises(ValidationError):
        alloc.allocate(np.array([[0.01]]))


def test_qnas_dense_admission_accounts_for_workload_shape():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.qml.qnas import DifferentiableQuantumNAS, QNASConfig

    obs = PauliString("Z" * 17)
    nas = DifferentiableQuantumNAS(QNASConfig(n_qubits=17, n_layers=1), observable=obs)
    with compute_context(policy=ComputePolicy(max_memory_mb=128)):
        assert nas._dense_workspace_fits(1, 1, obs)
        assert not nas._dense_workspace_fits(100, 100, obs)
    with compute_context(policy=ComputePolicy(max_memory_mb=1)):
        assert not nas._dense_workspace_fits(1, 1, obs)
