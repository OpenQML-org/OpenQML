"""Correctness, lazy-import hygiene, and performance tests for adaptive simulation."""

import json
import os
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.runtime.backends import ExecutionOptions
from openqml.sim.adaptive import (
    AdaptiveBackend,
    AdaptivePlan,
    CircuitProfile,
    ExecutionCandidate,
    _clear_adaptive_caches,
    analyze_circuit,
    plan_execution,
)


def _median_ms(fn, runs=5):
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def _build_clifford_circuit(num_qubits=128, num_blocks=600, seed=31):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(num_qubits)
    for _ in range(num_blocks):
        a, b = rng.sample(range(num_qubits), 2)
        builder.h(a).s(b).cx(a, b)
    return builder.build()


def _build_mps_chain(num_qubits=64, depth=4, seed=7):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(num_qubits)
    for layer in range(depth):
        for q in range(num_qubits):
            builder.ry(rng.uniform(-1.0, 1.0), q).rz(rng.uniform(-1.0, 1.0), q)
        for q in range(layer % 2, num_qubits - 1, 2):
            builder.cx(q, q + 1)
    return builder.build()


def _build_disconnected_blocks(num_blocks=4, block_size=4, depth=3, seed=19):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(num_blocks * block_size)
    for blk in range(num_blocks):
        base = blk * block_size
        for _ in range(depth):
            for q in range(block_size):
                builder.ry(rng.uniform(-1.0, 1.0), base + q)
            for q in range(block_size - 1):
                builder.cx(base + q, base + q + 1)
    return builder.build()


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.sim; "
        "import openqml.sim.adaptive; "
        "loaded = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    env = os.environ.copy()
    src_path = os.path.abspath("src")
    env["PYTHONPATH"] = (
        src_path if not env.get("PYTHONPATH") else f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_analyze_circuit_clifford_and_t_counts():
    cliff = oq.Circuit(4).h(0).s(1).sdg(2).sx(3).cx(0, 1).cz(1, 2).swap(2, 3).barrier()
    p_cliff = analyze_circuit(cliff)
    assert isinstance(p_cliff, CircuitProfile)
    assert p_cliff.is_clifford is True
    assert p_cliff.t_count == 0
    assert p_cliff.non_clifford_count == 0
    assert p_cliff.all_unitary_gates is False  # contains barrier
    assert p_cliff.has_effects is False
    assert p_cliff.one_qubit_count == 4
    assert p_cliff.two_qubit_count == 3
    assert p_cliff.multi_qubit_count == 0
    assert p_cliff.max_arity == 2
    assert p_cliff.active_qubit_count == 4
    assert p_cliff.active_qubit_mask == 0b1111
    assert p_cliff.num_components == 1
    assert p_cliff.max_component_size == 4
    assert p_cliff.is_single_connected_component is True
    assert p_cliff.bandwidth == 1
    assert p_cliff.cutwidth == 1

    near_cliff = oq.Circuit(3).h(0).t(0).cx(0, 1).tdg(1).cx(1, 2).t(2)
    p_near = analyze_circuit(near_cliff)
    assert p_near.is_clifford is False
    assert p_near.t_count == 3
    assert p_near.non_clifford_count == 3
    assert p_near.all_unitary_gates is True
    assert p_near.bandwidth == 1
    assert p_near.cutwidth == 1


def test_analyze_circuit_graph_metrics_and_edge_cases():
    # Empty idle register
    p_empty = analyze_circuit(oq.Circuit(5))
    assert p_empty.active_qubit_count == 0
    assert p_empty.active_qubit_mask == 0
    assert p_empty.num_components == 5
    assert p_empty.max_component_size == 1
    assert p_empty.is_single_connected_component is False
    assert p_empty.bandwidth == 0
    assert p_empty.cutwidth == 0

    # Star graph: qubit 0 connected to 1..5 -> bandwidth=5, cutwidth=5
    star = oq.Circuit(6).h(0).cx(0, 1).cx(0, 2).cx(0, 3).cx(0, 4).cx(0, 5)
    p_star = analyze_circuit(star)
    assert p_star.num_components == 1
    assert p_star.max_component_size == 6
    assert p_star.bandwidth == 5
    assert p_star.cutwidth == 5
    assert p_star.two_qubit_edge_count == 5

    # Disconnected 4x4q blocks
    disc = _build_disconnected_blocks(4, 4, depth=2)
    p_disc = analyze_circuit(disc)
    assert p_disc.num_components == 4
    assert p_disc.max_component_size == 4
    assert p_disc.is_single_connected_component is False
    assert p_disc.bandwidth == 1
    assert p_disc.cutwidth == 1

    # Multi-qubit gate (CCX)
    ccx_circ = oq.Circuit(8).h(0).ccx(0, 3, 7)
    p_ccx = analyze_circuit(ccx_circ)
    assert p_ccx.multi_qubit_count == 1
    assert p_ccx.max_arity == 3
    assert p_ccx.bandwidth == 7
    assert p_ccx.cutwidth == 1
    assert p_ccx.active_qubit_count == 3
    assert p_ccx.num_components == 6  # 1 component of size 3 + 5 idle qubits

    # Huge sparse register (10^8 qubits) must stay O(G) in time and memory
    huge_n = 10**8
    huge = oq.Circuit(huge_n).h(0).cx(0, huge_n - 1).measure(huge_n - 1, 0)
    t0 = time.perf_counter()
    p_huge = analyze_circuit(huge)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert p_huge.active_qubit_mask is None
    assert p_huge.active_qubit_count == 2
    assert p_huge.bandwidth == huge_n - 1
    assert p_huge.cutwidth == 1
    assert p_huge.has_measurements is True
    assert p_huge.measurement_count == 1
    assert p_huge.has_effects is True


def test_structural_fingerprint_parameter_invariance():
    c1 = oq.Circuit(4).ry(0.1, 0).rz(0.2, 1).cx(0, 1).ry(0.3, 2).cx(1, 2).cx(2, 3)
    c2 = oq.Circuit(4).ry(1.7, 0).rz(-0.8, 1).cx(0, 1).ry(2.5, 2).cx(1, 2).cx(2, 3)
    c3 = oq.Circuit(4).rx(0.1, 0).rz(0.2, 1).cx(0, 1).ry(0.3, 2).cx(1, 2).cx(2, 3)
    p1, p2, p3 = analyze_circuit(c1), analyze_circuit(c2), analyze_circuit(c3)
    assert p1.structural_fingerprint == p2.structural_fingerprint
    assert p1.structural_fingerprint != p3.structural_fingerprint


def test_exact_equivalence_across_all_routed_methods():
    # 1. Non-Clifford 6-qubit chain: compare all exact CPU methods against dense statevector
    chain = _build_mps_chain(6, depth=2, seed=11)
    obs = (oq.PauliString("XYZXYZ"), oq.PauliString("Z" * 6), oq.PauliString("IIXXII"))
    ref = oq.expectations(chain, obs)

    for method in ("pauli", "mps", "components", "tensor-network", "statevector", "density"):
        plan = plan_execution(chain, obs, method=method, max_memory_mb=64)
        assert isinstance(plan, AdaptivePlan)
        assert plan.supported and plan.selected_method == method
        vals = plan.evaluate()
        assert np.allclose(vals, ref, atol=1e-12), f"Method {method} drifted from reference"
        report = json.loads(plan.to_json())
        assert report["selected_method"] == method
        assert report["supported"] is True

    # 2. Disconnected components auto-routing
    disc = _build_disconnected_blocks(3, 3, depth=2, seed=5)
    disc_obs = (oq.PauliString("Z" * 9), oq.PauliString("XXXIIIIII"))
    disc_ref = oq.expectations(disc, disc_obs)
    disc_plan = plan_execution(disc, disc_obs, max_memory_mb=64, max_pauli_terms=4, max_bond_dimension=1)
    assert disc_plan.selected_method == "components"
    assert np.allclose(disc_plan.evaluate(), disc_ref, atol=1e-12)

    # 3. Single-qubit product circuit MPS fast-path matches dense exactly
    prod = oq.Circuit(6)
    for q in range(6):
        prod = prod.ry(0.2 * (q + 1), q).rz(-0.1 * q, q)
    prod_plan = plan_execution(prod, obs, method="mps", max_memory_mb=64)
    assert prod_plan.selected_method == "mps"
    assert prod_plan.mps_profile["max_bond"] == 1
    assert prod_plan.mps_profile["workspace_bytes"] == 6 * 288 + 1280
    assert np.allclose(prod_plan.evaluate(), oq.expectations(prod, obs), atol=1e-12)

    # 4. Noisy + mid-circuit feedback routes to density
    noisy = (
        oq.Circuit(2)
        .h(0)
        .measure(0, 0)
        .if_else(oq.ClassicalCondition((0,), 1), oq.Circuit(2).x(1))
        .amplitude_damping(0.15, 1)
    )
    noisy_obs = (oq.PauliString("ZI"), oq.PauliString("IZ"))
    noisy_plan = plan_execution(noisy, noisy_obs, max_memory_mb=32)
    assert noisy_plan.selected_method == "density"
    assert np.allclose(noisy_plan.evaluate(), oq.expectations(noisy, noisy_obs), atol=1e-12)


def test_adaptive_backend_parameter_sweeps_and_mixed_templates():
    theta = oq.Parameter("theta")
    phi = oq.Parameter("phi")
    tpl_a = oq.Circuit(4).ry(theta, 0).rz(phi, 1).cx(0, 1).cx(1, 2).ry(theta, 3).cx(2, 3)
    tpl_b = oq.Circuit(4).rx(theta, 0).ry(phi, 1).cz(0, 1).cx(1, 2).rz(phi, 3)
    obs = (oq.PauliString("ZZZZ"), oq.PauliString("XXII"), oq.PauliString("IIYY"))

    # Contiguous single-template sweep
    sweep = [tpl_a.bind({"theta": 0.1 * i, "phi": -0.05 * i}) for i in range(24)]
    backend = AdaptiveBackend()
    opts = ExecutionOptions(max_memory_mb=64)
    actual = backend.expectations_batch(sweep, obs, options=opts)
    expected = np.array([oq.expectations(c, obs) for c in sweep])
    assert np.allclose(actual, expected, atol=1e-12)

    # Interleaved multi-template batch (non-contiguous row indices)
    mixed = []
    for i in range(10):
        mixed.append(tpl_a.bind({"theta": 0.15 * i, "phi": 0.07 * i}))
        mixed.append(tpl_b.bind({"theta": -0.12 * i, "phi": 0.21 * i}))
    actual_mixed = backend.expectations_batch(mixed, obs, options=opts)
    expected_mixed = np.array([oq.expectations(c, obs) for c in mixed])
    assert np.allclose(actual_mixed, expected_mixed, atol=1e-12)

    # run, run_density, sample_batch compatibility
    sv = backend.run(sweep[0], options=opts)
    assert np.allclose(sv, oq.statevector(sweep[0]), atol=1e-12)
    dm = backend.run_density(sweep[0], options=opts)
    assert np.allclose(dm, oq.density_matrix(sweep[0]), atol=1e-12)
    counts = backend.sample_batch([oq.Circuit(2).h(0).cx(0, 1)], 32, options=ExecutionOptions(seed=42))
    assert len(counts) == 1 and sum(counts[0].values()) == 32


def test_benchmark_caching_and_routing_speedups():
    cliff = _build_clifford_circuit(128, 600, seed=31)
    rng = random.Random(31)
    cliff_obs = tuple(
        oq.PauliString("".join(rng.choice("IXYZ") for _ in range(128))) for _ in range(7)
    )

    _clear_adaptive_caches()
    t_analyze_cold = _median_ms(lambda: (_clear_adaptive_caches(), analyze_circuit(cliff)), runs=5)
    analyze_circuit(cliff)
    t_analyze_warm = _median_ms(lambda: analyze_circuit(cliff), runs=5)
    assert t_analyze_cold < 25.0
    assert t_analyze_warm < t_analyze_cold / 10.0

    _clear_adaptive_caches()
    t_plan_cold = _median_ms(
        lambda: (_clear_adaptive_caches(), plan_execution(cliff, cliff_obs, max_memory_mb=64)),
        runs=3,
    )
    plan_execution(cliff, cliff_obs, max_memory_mb=64)
    t_plan_warm = _median_ms(
        lambda: plan_execution(cliff, cliff_obs, max_memory_mb=64), runs=5
    )
    assert t_plan_warm < t_plan_cold / 20.0

    # MPS plan cache speedup
    mps_circ = _build_mps_chain(64, depth=4, seed=7)
    mps_obs = (oq.PauliString("Z" * 64), oq.PauliString("X" * 64))
    _clear_adaptive_caches()
    t_mps_cold = _median_ms(
        lambda: (
            _clear_adaptive_caches(),
            plan_execution(mps_circ, mps_obs, max_memory_mb=64, max_pauli_terms=4),
        ),
        runs=3,
    )
    plan_execution(mps_circ, mps_obs, max_memory_mb=64, max_pauli_terms=4)
    t_mps_warm = _median_ms(
        lambda: plan_execution(mps_circ, mps_obs, max_memory_mb=64, max_pauli_terms=4),
        runs=5,
    )
    assert t_mps_warm < t_mps_cold / 10.0
