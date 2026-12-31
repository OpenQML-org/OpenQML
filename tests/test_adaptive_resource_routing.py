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


def test_exact_proof_coefficient_capacity_is_configurable_and_scoped():
    import openqml as oq
    from openqml.errors import ResourceError

    theta = oq.Parameter("x")
    angle = theta * theta
    for _ in range(150):
        angle = angle * (2.0**100)
    source = Circuit(1).rz(angle, 0).rz(angle, 0)
    target = Circuit(1).rz(angle + angle, 0)
    limits = dict(max_terms=1024, max_work=100_000, max_memory_mb=128)
    with pytest.raises(ResourceError, match="coefficient complexity"):
        oq.prove_equivalence(source, target, max_coefficient_bits=4096, **limits)
    proof = oq.prove_equivalence(source, target, max_coefficient_bits=20_000, **limits)
    assert proof.proven and proof.coefficient_limit_bits == 20_000
    assert proof.to_dict()["coefficient_limit_bits"] == 20_000
    assert proof.check(source, target, **limits)
    with pytest.raises(ResourceError, match="coefficient complexity"):
        oq.prove_equivalence(source, target, max_coefficient_bits=4096, **limits)


def test_graph_profiler_handles_dense_and_sparse_wide_registers():
    from openqml.ir.core import CircuitBuilder
    from openqml.sim.adaptive import analyze_circuit

    dense = CircuitBuilder(6000)
    for q in range(6000):
        dense.h(q)
    profile = analyze_circuit(dense.build())
    assert profile.active_qubit_count == 6000
    assert profile.active_qubit_mask == (1 << 6000) - 1
    sparse = analyze_circuit(Circuit(10**8).cx(0, 10**8 - 1))
    assert sparse.active_qubit_mask is None
    assert sparse.active_qubit_count == 2
    assert sparse.cutwidth == 1


def test_mps_factorization_device_and_shape_based_native_qr():
    from openqml.errors import ValidationError
    from openqml.sim._mps import (
        _move_center,
        _native_center_preferred,
        _validate_factorization_device,
        mps_factorization_device,
    )

    assert _validate_factorization_device("cuda:3") == "cuda:3"
    assert _validate_factorization_device("xpu:1") == "xpu:1"
    with pytest.raises(ValidationError):
        _validate_factorization_device("cuda:-1")
    rng = np.random.default_rng(51)
    a = rng.normal(size=(3, 2, 4)) + 1j * rng.normal(size=(3, 2, 4))
    b = rng.normal(size=(4, 2, 5)) + 1j * rng.normal(size=(4, 2, 5))
    reference = np.tensordot(a, b, axes=1)
    with mps_factorization_device("cpu", native_qr_work_limit=0):
        assert not _native_center_preferred(a, b, 1)
        lapack = [a.copy(), b.copy()]
        _move_center(lapack, 0, 1)
    with mps_factorization_device("cpu", native_qr_work_limit=100_000):
        assert _native_center_preferred(a, b, 1)
        native = [a.copy(), b.copy()]
        _move_center(native, 0, 1)
    np.testing.assert_allclose(np.tensordot(*lapack, axes=1), reference, atol=1e-12)
    np.testing.assert_allclose(np.tensordot(*native, axes=1), reference, atol=1e-12)


def test_register_amplitude_damping_preserves_trace_and_adjoint():
    from openqml.quantumai.quantum_continuum_fusion import (
        _apply_kraus,
        _register_amplitude_damping,
        _register_petz_recovery,
        _two_qubit_amplitude_damping_kraus,
    )

    rng = np.random.default_rng(52)
    for dim in (4, 8, 16):
        x = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = x @ x.conj().T
        rho /= np.trace(rho)
        obs = np.diag(np.arange(dim))
        noisy = _register_amplitude_damping(rho, 0.27)
        adj = _register_amplitude_damping(obs, 0.27, adjoint=True)
        np.testing.assert_allclose(np.trace(noisy), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.trace(noisy @ obs), np.trace(rho @ adj), atol=1e-12)
        assert np.linalg.eigvalsh(noisy).min() >= -1e-12
        if dim == 4:
            np.testing.assert_allclose(
                noisy, _apply_kraus(rho, _two_qubit_amplitude_damping_kraus(0.27)), atol=1e-12
            )
        recovered = _register_petz_recovery(noisy, rho, 0.27)
        np.testing.assert_allclose(recovered, rho, atol=1e-10)


@pytest.mark.parametrize("n", [1, 3, 5])
def test_metrology_odd_spins_and_deterministic_parity(n):
    from openqml.quantumai import QuantumMetrologyHeisenbergEngine

    result = QuantumMetrologyHeisenbergEngine(n).run_heisenberg_sensing(
        phi_true=0.0, dephasing_gamma=0.0, twist_angles=[0.0, 0.1, 0.3]
    )
    assert result.ghz_qfi == pytest.approx(n**2)
    assert result.parity_classical_fisher_info == pytest.approx(n**2)
    assert result.post_collapse_norm == pytest.approx(1.0)
    assert sum(result.born_parity_probs) == pytest.approx(1.0)


def test_distributed_host_tables_share_cache_budget_and_are_immutable():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.multi_node import (
        MultiNodeStateSimulator,
        _local_pauli_plan,
        _rank_group_table,
    )

    with compute_context(policy=ComputePolicy(cache_entries=3, cache_bytes=4096)) as kernel:
        table = _rank_group_table(3, (0, 2))
        np.testing.assert_array_equal(table, [[0, 1, 4, 5], [2, 3, 6, 7]])
        assert _rank_group_table(3, (0, 2)) is table
        assert not table.flags.writeable
        source, phase = _local_pauli_plan("YZ")
        assert source is not None and phase is not None
        assert not source.flags.writeable and not phase.flags.writeable
        mat, inverse = MultiNodeStateSimulator()._get_fixed_gate_and_inverse(
            "h", None, np.dtype("complex128")
        )
        assert not mat.flags.writeable and not inverse.flags.writeable
        np.testing.assert_allclose(mat @ inverse, np.eye(2), atol=1e-12)
        assert kernel.cache_info()["entries"] == 3
        assert 0 < kernel.cache_info()["bytes"] <= 4096
        # These larger tables can be computed but cannot be retained.
        large = _rank_group_table(12, (0, 1))
        assert _rank_group_table(12, (0, 1)) is not large
        assert kernel.cache_info()["bytes"] <= 4096
        kernel.clear_cache()
        assert kernel.cache_info()["bytes"] == 0

    with compute_context(policy=ComputePolicy(cache_entries=0, cache_bytes=0)) as kernel:
        first = _rank_group_table(3, (0,))
        assert _rank_group_table(3, (0,)) is not first
        assert kernel.cache_info()["entries"] == 0
    with compute_context(policy=ComputePolicy(max_memory_mb=0.001)):
        from openqml.errors import ResourceError

        with pytest.raises(ResourceError, match="Rank-group index workspace"):
            _rank_group_table(10, (0,))
        with pytest.raises(ResourceError, match="Local Pauli index workspace"):
            _local_pauli_plan("Y" * 10)


def test_adaptive_profile_cache_is_weak_and_respects_byte_limit():
    import gc
    import weakref

    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.adaptive import analyze_circuit

    with compute_context(policy=ComputePolicy(cache_entries=8, cache_bytes=8192)) as kernel:
        circ = Circuit(4).h(0).cx(0, 3)
        profile = analyze_circuit(circ)
        assert analyze_circuit(circ) is profile
        assert kernel.cache_info()["bytes"] > 0
        weak = weakref.ref(circ)
        del circ
        gc.collect()
        assert weak() is None
        kernel.clear_cache()
        assert kernel.cache_info()["entries"] == 0
    with compute_context(policy=ComputePolicy(cache_bytes=1)) as kernel:
        circ = Circuit(4).h(0)
        assert analyze_circuit(circ) is not analyze_circuit(circ)
        assert kernel.cache_info()["bytes"] == 0


def test_causal_wire_index_routes_by_active_density_and_budget():
    from collections.abc import Mapping

    from openqml import CircuitBuilder
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.execution import _indexed_backward_cone, analyze_circuit

    builder = CircuitBuilder(6000)
    for wire in range(6000):
        builder.h(wire)
    builder.cx(0, 5999)
    circuit = builder.build()
    with compute_context(policy=ComputePolicy(max_memory_mb=2)):
        dense = analyze_circuit(circuit)
        assert isinstance(dense.wire_positions, tuple)
        cone = _indexed_backward_cone(dense, 1 << 5999)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.01)):
        sparse = analyze_circuit(circuit)
        assert isinstance(sparse.wire_positions, Mapping)
        assert _indexed_backward_cone(sparse, 1 << 5999) == cone
    huge = analyze_circuit(Circuit(10**7).h(0).cx(0, 10**7 - 1))
    assert isinstance(huge.wire_positions, Mapping)
    assert len(huge.wire_positions) == 2


def test_trajectory_observable_tile_size_tracks_state_shape_and_budget():
    from openqml.compute.kernel import ComputePolicy, compute_context

    small = np.empty((128, 2), dtype=np.complex128)
    large = np.empty((4096, 2), dtype=np.complex128)
    with compute_context(policy=ComputePolicy(max_memory_mb=64)):
        assert _CompiledObservables._tile_rows(large) > _CompiledObservables._tile_rows(small)
        large_tile = _CompiledObservables._tile_rows(large)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.01)):
        assert 0 < _CompiledObservables._tile_rows(large) < large_tile


def test_adaptive_execution_plan_cache_respects_active_kernel_and_byte_budget():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.adaptive import plan_execution

    circuit = Circuit(3).h(0).cx(0, 2).ry(0.2, 1)
    obs = (PauliString("ZII"), PauliString("IZZ"))
    expected = np.array([0.0, 0.0])
    with compute_context(policy=ComputePolicy(cache_entries=16, cache_bytes=1 << 20)) as kernel:
        first = plan_execution(circuit, obs, method="pauli", max_memory_mb=16)
        assert plan_execution(circuit, obs, method="pauli", max_memory_mb=16) is first
        np.testing.assert_allclose(first.evaluate(), expected, atol=1e-12)
        retained = kernel.cache_info()["bytes"]
        assert 0 < retained <= 1 << 20
        with compute_context(policy=ComputePolicy(cache_entries=0, cache_bytes=0)) as disabled:
            a = plan_execution(circuit, obs, method="pauli", max_memory_mb=16)
            b = plan_execution(circuit, obs, method="pauli", max_memory_mb=16)
            assert a is not b and a is not first
            np.testing.assert_allclose(b.evaluate(), expected, atol=1e-12)
            assert disabled.cache_info()["entries"] == disabled.cache_info()["bytes"] == 0
        assert plan_execution(circuit, obs, method="pauli", max_memory_mb=16) is first
        kernel.clear_cache()
        assert kernel.cache_info()["entries"] == 0
    with compute_context(policy=ComputePolicy(cache_bytes=1024)) as limited:
        a = plan_execution(circuit, obs, method="pauli", max_memory_mb=16)
        b = plan_execution(circuit, obs, method="pauli", max_memory_mb=16)
        assert a is not b
        np.testing.assert_allclose(a.evaluate(), b.evaluate(), atol=1e-12)
        assert limited.cache_info()["bytes"] <= 1024


def test_adaptive_mps_runner_uses_shared_compute_policy():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.adaptive import _get_mps_runner

    with compute_context(policy=ComputePolicy(cache_entries=4, cache_bytes=16384)) as kernel:
        first = _get_mps_runner(12, 20, 100)
        assert _get_mps_runner(12, 20, 100) is first
        assert kernel.cache_info()["entries"] == 1
        with compute_context(policy=ComputePolicy(cache_bytes=0)) as disabled:
            second = _get_mps_runner(12, 20, 100)
            assert second is not first
            assert second is not _get_mps_runner(12, 20, 100)
            assert disabled.cache_info()["entries"] == 0
        assert _get_mps_runner(12, 20, 100) is first


def test_execution_structure_cache_does_not_retain_mutable_arrays():
    from openqml.compute.kernel import ComputeKernel, ComputePolicy

    kernel = ComputeKernel(ComputePolicy(cache_bytes=16384))
    numeric = np.arange(16)
    a = kernel._execution_plan("test-structure", ("shape",), lambda: numeric)
    assert a is numeric
    assert kernel.cache_info()["entries"] == 0
    numeric.flags.writeable = False
    b = kernel._execution_plan("test-structure", ("shape",), lambda: numeric)
    assert kernel._execution_plan("test-structure", ("shape",), lambda: None) is b
    assert kernel.cache_info()["bytes"] >= numeric.nbytes
