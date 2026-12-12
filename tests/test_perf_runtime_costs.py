"""Correctness and performance tests for runtime cost modeling and resource estimation."""

import json
import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from openqml.runtime.costs import (
    _OBSERVABLE_CACHE,
    _OBSERVABLE_CACHE_MAXSIZE,
    _RESOURCE_FP_CACHE,
    _RESOURCE_ID_CACHE,
    _RESOURCE_CACHE_MAXSIZE,
    _SPARSE_DEPTH_THRESHOLD,
    CircuitResourceEstimate,
    ExecutionCost,
    ExecutionProfile,
    MemoryFlopEstimate,
    SchedulingPolicy,
    SchedulingRequest,
    TrainingWorkload,
    _compute_qwc_groups,
    clear_cost_caches,
    estimate_circuit_resources,
    estimate_cost,
    estimate_memory_flops,
    select_cost,
)


def _reference_qwc_groups(observables):
    words = {
        sites
        for obs in observables
        for term in _pauli_terms(obs)
        if term.coefficient and (sites := _pauli_sites(term))
    }
    bases = []
    for sites in sorted(words, key=lambda word: (-len(word), word)):
        for basis in bases:
            if all(basis.get(wire, axis) == axis for wire, axis in sites):
                basis.update(sites)
                break
        else:
            bases.append(dict(sites))
    return max(1, len(bases))


def _reference_select_cost(costs, policy):
    from openqml.runtime.costs import check_cost

    eligible = []
    for i, cost in enumerate(costs):
        try:
            check_cost(cost, policy)
        except ResourceError:
            continue
        eligible.append(i)
    if not eligible:
        raise ResourceError("No finite forecast satisfies the scheduling constraints.")
    values = {
        i: (costs[i].upper_seconds, costs[i].upper_cost, costs[i].estimated_rmse) for i in eligible
    }
    frontier = [
        i
        for i, x in values.items()
        if not any(
            all(a <= b for a, b in zip(y, x, strict=True))
            and any(a < b for a, b in zip(y, x, strict=True))
            for y in values.values()
        )
    ]
    weights = (policy.time_weight, policy.cost_weight, policy.error_weight)
    scale = max(weights) or 1
    references = (policy.max_seconds or 1, policy.max_cost or 1, policy.max_rmse or 1)

    def score(i):
        v = [(w / scale) * (values[i][k] / references[k]) for k, w in enumerate(weights)]
        return max(v) + 1e-6 * sum(v), i

    ranked = tuple(sorted(frontier, key=score))
    return ranked[0], ranked


def _reference_multipass_resources(circuit):
    t_gates = {"t", "tdg"}
    clifford_gates = {
        "id",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "iswap",
    }
    non_gate_ops = {
        "barrier",
        "measure",
        "reset",
        "if_else",
        "while_loop",
        "break_loop",
        "continue_loop",
        "classical_set",
        "index_error",
    }
    skip_depth = {
        "barrier",
        "if_else",
        "while_loop",
        "break_loop",
        "continue_loop",
        "classical_set",
        "index_error",
    }
    ops = circuit.operations

    # Separate passes over ops for each metric
    total_ops = len(ops)
    measurement_count = sum(1 for op in ops if op.name == "measure")
    reset_count = sum(1 for op in ops if op.name == "reset")
    gates = [op for op in ops if op.name not in non_gate_ops]
    gate_count = len(gates)
    single_q = sum(1 for op in gates if len(op.qubits) == 1)
    two_q = sum(1 for op in gates if len(op.qubits) == 2)
    multi_q = sum(1 for op in gates if len(op.qubits) >= 3)
    t_count = sum(1 for op in gates if op.name in t_gates)
    clifford_count = sum(1 for op in gates if op.name in clifford_gates)
    non_clifford_count = gate_count - clifford_count
    active = {q for op in ops if op.name not in skip_depth for q in op.qubits}

    depth = {}
    for op in ops:
        if not op.qubits or op.name in skip_depth:
            continue
        d = max((depth.get(q, 0) for q in op.qubits), default=0) + 1
        for q in op.qubits:
            depth[q] = d

    two_q_depth = {}
    for op in gates:
        if len(op.qubits) >= 2:
            d = max((two_q_depth.get(q, 0) for q in op.qubits), default=0) + 1
            for q in op.qubits:
                two_q_depth[q] = d

    t_depth = {}
    for op in gates:
        if op.name in t_gates:
            q = op.qubits[0]
            t_depth[q] = t_depth.get(q, 0) + 1
        elif len(op.qubits) >= 2:
            m = max((t_depth.get(q, 0) for q in op.qubits), default=0)
            if m:
                for q in op.qubits:
                    t_depth[q] = m

    return {
        "num_qubits": circuit.num_qubits,
        "active_qubits": len(active),
        "total_ops": total_ops,
        "gate_count": gate_count,
        "single_qubit_gates": single_q,
        "two_qubit_gates": two_q,
        "multi_qubit_gates": multi_q,
        "t_count": t_count,
        "clifford_count": clifford_count,
        "non_clifford_count": non_clifford_count,
        "measurement_count": measurement_count,
        "reset_count": reset_count,
        "depth": max(depth.values(), default=0),
        "two_qubit_depth": max(two_q_depth.values(), default=0),
        "t_depth": max(t_depth.values(), default=0),
    }


def _make_sparse_hamiltonian(n_qubits, n_terms, seed=42):
    rng = np.random.default_rng(seed)
    axes = ("X", "Y", "Z")
    terms = []
    for i in range(n_terms):
        q0 = i % (n_qubits - 1)
        q1 = (q0 + 1 + (i // max(1, n_qubits // 4))) % n_qubits
        if q0 == q1:
            q1 = (q0 + 1) % n_qubits
        a0 = axes[int(rng.integers(0, 3))]
        a1 = axes[int(rng.integers(0, 3))]
        terms.append(SparsePauliString(n_qubits, ((q0, a0), (q1, a1)), float(rng.uniform(-1, 1))))
    return SparseHamiltonian(tuple(terms))


def _make_circuit(n_qubits, n_gates, seed=0):
    rng = np.random.default_rng(seed)
    ops = []
    for i in range(n_gates):
        rem = i % 6
        q0 = int(rng.integers(0, n_qubits - 2)) if n_qubits >= 3 else 0
        if rem == 0:
            ops.append(Operation("h", (q0,)))
        elif rem == 1:
            ops.append(Operation("cx", (q0, q0 + 1)))
        elif rem == 2:
            ops.append(Operation("t", (q0,)))
        elif rem == 3:
            ops.append(Operation("rz", (q0,), (float(rng.uniform(-3.14, 3.14)),)))
        elif rem == 4 and n_qubits >= 3:
            ops.append(Operation("ccx", (q0, q0 + 1, q0 + 2)))
        else:
            ops.append(Operation("tdg", (q0 + 1,)))
    return Circuit(n_qubits, tuple(ops))


def _median_ms(fn, runs=5, before_each=None):
    if before_each:
        before_each()
    fn()
    samples = []
    for _ in range(runs):
        if before_each:
            before_each()
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def test_strict_lazy_imports():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.runtime\n"
        "import openqml.runtime.costs\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpectedly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_qwc_measurement_groups_exact_equivalence():
    clear_cost_caches()

    # Empty and identity-only cases
    assert _compute_qwc_groups(()) == _reference_qwc_groups(()) == 1
    ident = (PauliString("IIII", 1.5), PauliString("IIII", 0.0))
    assert _compute_qwc_groups(ident) == _reference_qwc_groups(ident) == 1

    # Dense Hamiltonian with mixed commuting/non-commuting terms and zero coeff
    dense_ham = Hamiltonian(
        (
            PauliString("XXII", 1.0),
            PauliString("ZZII", 0.5),
            PauliString("XYII", -0.3),
            PauliString("IIXZ", 0.7),
            PauliString("IIYX", 0.2),
            PauliString("ZZZZ", 0.0),
            PauliString("XIZI", 0.4),
            PauliString("YIZI", 0.9),
        )
    )
    assert _compute_qwc_groups((dense_ham,)) == _reference_qwc_groups((dense_ham,))

    # High-conflict sparse Hamiltonians across 50q, 1000q, 10000q
    for nq, n_terms, seed in [(50, 200, 1), (1000, 600, 2), (10000, 800, 3)]:
        ham = _make_sparse_hamiltonian(nq, n_terms, seed=seed)
        got = _compute_qwc_groups((ham,))
        expected = _reference_qwc_groups((ham,))
        assert got == expected


def test_estimate_cost_exact_equivalence_at_scale():
    clear_cost_caches()
    profile = ExecutionProfile(
        circuit_seconds=0.002,
        queue_seconds=0.5,
        latency_seconds=0.1,
        shot_seconds=1e-5,
        cost_per_second=0.25,
        cost_per_job=0.05,
        cost_per_circuit=0.001,
        cost_per_shot=1e-6,
        noise_bias=0.001,
        variance=1.0,
        shots=1024,
        max_batch_size=32,
        concurrency=4,
    )
    policy = SchedulingPolicy(time_weight=1.0, cost_weight=0.5, error_weight=0.25)

    for nq, n_terms in [(50, 120), (1000, 400), (10000, 500)]:
        ham = _make_sparse_hamiltonian(nq, n_terms, seed=nq)
        circ = _make_circuit(nq, 60, seed=nq)
        req = SchedulingRequest(
            circuits=(circ,),
            observables=(ham,),
            task="expectations",
            options=None,
            workload=TrainingWorkload(steps=5, gradient_evaluations=4),
        )
        clear_cost_caches()
        cold = estimate_cost(profile, req, policy, exact=False)
        warm = estimate_cost(profile, req, policy, exact=False)
        assert cold == warm

        expected_groups = _reference_qwc_groups((ham,))
        explicit_profile = ExecutionProfile(
            circuit_seconds=0.002,
            queue_seconds=0.5,
            latency_seconds=0.1,
            shot_seconds=1e-5,
            cost_per_second=0.25,
            cost_per_job=0.05,
            cost_per_circuit=0.001,
            cost_per_shot=1e-6,
            noise_bias=0.001,
            variance=1.0,
            shots=1024,
            max_batch_size=32,
            concurrency=4,
            measurement_groups=expected_groups,
        )
        ref = estimate_cost(explicit_profile, req, policy, exact=False)
        assert cold == ref


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_select_cost_exact_pareto_equivalence(seed):
    rng = np.random.default_rng(seed)
    policy = SchedulingPolicy(
        max_seconds=90.0,
        max_cost=90.0,
        max_rmse=0.09,
        time_weight=1.0,
        cost_weight=0.7,
        error_weight=0.4,
    )
    costs = []
    for _ in range(150):
        s = float(rng.uniform(1.0, 100.0))
        c = float(rng.uniform(1.0, 100.0))
        e = float(rng.uniform(0.001, 0.1))
        costs.append(
            ExecutionCost(
                seconds=s,
                upper_seconds=s,
                cost=c,
                upper_cost=c,
                estimated_rmse=e,
                shots=1024,
                physical_shots=1024,
                circuit_evaluations=10,
                provider_jobs=1,
                source="declared",
            )
        )
    # Inject exact duplicate triples and coordinate ties
    costs.append(costs[0])
    costs.append(
        ExecutionCost(
            seconds=costs[1].seconds,
            upper_seconds=costs[1].upper_seconds,
            cost=costs[2].cost,
            upper_cost=costs[2].upper_cost,
            estimated_rmse=costs[3].estimated_rmse,
            shots=1024,
            physical_shots=1024,
            circuit_evaluations=10,
            provider_jobs=1,
            source="declared",
        )
    )
    assert select_cost(costs, policy) == _reference_select_cost(costs, policy)


def test_select_cost_tie_edge_cases():
    policy = SchedulingPolicy(time_weight=1.0, cost_weight=1.0, error_weight=1.0)
    triples = [
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 4.0),
        (1.0, 3.0, 2.0),
        (1.0, 2.0, 3.0),
        (2.0, 2.0, 3.0),
        (2.0, 1.0, 5.0),
        (2.0, 2.0, 1.5),
        (0.5, 5.0, 5.0),
    ]
    costs = [
        ExecutionCost(
            seconds=s,
            upper_seconds=s,
            cost=c,
            upper_cost=c,
            estimated_rmse=e,
            shots=1024,
            physical_shots=1024,
            circuit_evaluations=1,
            provider_jobs=1,
            source="declared",
        )
        for s, c, e in triples
    ]
    assert select_cost(costs, policy) == _reference_select_cost(costs, policy)

    # All infeasible raises ResourceError
    strict = SchedulingPolicy(max_seconds=0.1)
    with pytest.raises(ResourceError):
        select_cost(costs, strict)


def test_estimate_circuit_resources_exact_equivalence():
    clear_cost_caches()

    # Small circuit with barriers, resets, measurements, T, Clifford, 3q gates
    c_small = Circuit(
        5,
        (
            Operation("h", (0,)),
            Operation("t", (0,)),
            Operation("cx", (0, 1)),
            Operation("t", (1,)),
            Operation("barrier", (0, 1, 2)),
            Operation("ccx", (0, 1, 2)),
            Operation("tdg", (2,)),
            Operation("rz", (3,), (0.5,)),
            Operation("reset", (3,)),
            Operation("measure", (0,), clbits=(0,)),
            Operation("measure", (2,), clbits=(1,)),
        ),
        num_clbits=2,
    )
    rep = estimate_circuit_resources(c_small)
    ref = _reference_multipass_resources(c_small)
    for key, val in ref.items():
        assert getattr(rep, key) == val
    assert rep.t_depth == 3
    assert rep.two_qubit_depth == 2
    assert isinstance(json.dumps(rep.to_dict()), str)

    # Dense array vs sparse dict boundary: 4096 vs 4097 qubits
    ops_boundary = (
        Operation("h", (0,)),
        Operation("cx", (0, 100)),
        Operation("t", (100,)),
        Operation("cx", (100, 4095)),
        Operation("tdg", (4095,)),
        Operation("ccx", (0, 100, 4095)),
    )
    c_dense = Circuit(_SPARSE_DEPTH_THRESHOLD, ops_boundary)
    c_sparse = Circuit(_SPARSE_DEPTH_THRESHOLD + 1, ops_boundary)
    r_dense = estimate_circuit_resources(c_dense)
    r_sparse = estimate_circuit_resources(c_sparse)
    for field in (
        "active_qubits",
        "total_ops",
        "gate_count",
        "single_qubit_gates",
        "two_qubit_gates",
        "multi_qubit_gates",
        "t_count",
        "clifford_count",
        "non_clifford_count",
        "depth",
        "two_qubit_depth",
        "t_depth",
    ):
        assert getattr(r_dense, field) == getattr(r_sparse, field)

    # 1,000q, 10,000q, and 1,000,000q circuits
    for nq, ng in [(1000, 500), (10_000, 500), (1_000_000, 400)]:
        circ = _make_circuit(nq, ng, seed=nq % 100)
        got = estimate_circuit_resources(circ)
        expected = _reference_multipass_resources(circ)
        for key, val in expected.items():
            assert getattr(got, key) == val


def test_unlimited_qubit_memory_and_flop_arithmetic():
    # Exact match with direct 2**n math for small n
    est20 = estimate_memory_flops(
        20, single_qubit_gates=100, two_qubit_gates=50, multi_qubit_gates=10, bond_dim=32
    )
    assert isinstance(est20, MemoryFlopEstimate)
    assert est20.statevector_log2_bytes == pytest.approx(math.log2((1 << 20) * 16))
    assert est20.density_matrix_log2_bytes == pytest.approx(math.log2((1 << 40) * 16))
    weighted = 8 * 100 + 16 * 50 + 32 * 10
    assert est20.statevector_log2_flops == pytest.approx(math.log2((1 << 20) * weighted))
    assert est20.density_matrix_log2_flops == pytest.approx(math.log2((1 << 40) * 2 * weighted))

    # Zero gates yields 0.0 log2 FLOPs
    est_zero = estimate_memory_flops(1000)
    assert est_zero.statevector_log2_flops == 0.0
    assert est_zero.density_matrix_log2_flops == 0.0

    # Arbitrary large qubit counts: zero OverflowError, exact finite values
    for nq in (1024, 10_000, 100_000, 1_000_000):
        est = estimate_memory_flops(nq, single_qubit_gates=500, two_qubit_gates=250, bond_dim=64)
        assert math.isfinite(est.statevector_log2_bytes)
        assert math.isfinite(est.density_matrix_log2_bytes)
        assert math.isfinite(est.statevector_log2_flops)
        assert math.isfinite(est.density_matrix_log2_flops)
        assert est.statevector_log2_bytes == float(nq) + 4.0
        assert est.density_matrix_log2_bytes == float(2 * nq) + 4.0
        assert est.mps_bytes == nq * 2 * 64 * 64 * 16
        assert est.stabilizer_bytes > 0
        assert est.stabilizer_flops > 0

    with pytest.raises(ValidationError):
        estimate_memory_flops(-1)
    with pytest.raises(ValidationError):
        estimate_memory_flops(10, bond_dim=0)


def test_bounded_caching_and_structural_fingerprint():
    clear_cost_caches()

    # Two distinct circuits with identical structure but different rotation angles
    c1 = Circuit(16, (Operation("rx", (0,), (0.1,)), Operation("cx", (0, 1))))
    c2 = Circuit(16, (Operation("rx", (0,), (2.7,)), Operation("cx", (0, 1))))
    r1 = estimate_circuit_resources(c1)
    r2 = estimate_circuit_resources(c2)
    assert isinstance(r1, CircuitResourceEstimate)
    assert r1.fingerprint == r2.fingerprint
    assert r1 is r2  # L2 structural fingerprint cache hit

    # L1 identity cache hit
    assert estimate_circuit_resources(c1) is r1

    # Cache remains strictly bounded under eviction
    for k in range(_RESOURCE_CACHE_MAXSIZE + 40):
        ck = Circuit(10, (Operation("rx", (k % 10,), (0.2,)),) * ((k % 5) + 1))
        estimate_circuit_resources(ck)
    assert len(_RESOURCE_ID_CACHE) <= _RESOURCE_CACHE_MAXSIZE
    assert len(_RESOURCE_FP_CACHE) <= _RESOURCE_CACHE_MAXSIZE

    for k in range(_OBSERVABLE_CACHE_MAXSIZE + 40):
        obs = (SparsePauliString(10, ((k % 10, "Z"),), float(k + 1)),)
        _compute_qwc_groups(obs)
        estimate_cost(
            ExecutionProfile(circuit_seconds=0.01, shots=64),
            SchedulingRequest(
                circuits=(c1,),
                observables=obs,
                task="expectations",
                options=None,
                workload=TrainingWorkload(),
            ),
            SchedulingPolicy(),
        )
    assert len(_OBSERVABLE_CACHE) <= _OBSERVABLE_CACHE_MAXSIZE

    clear_cost_caches()
    assert len(_OBSERVABLE_CACHE) == 0
    assert len(_RESOURCE_ID_CACHE) == 0
    assert len(_RESOURCE_FP_CACHE) == 0


def test_performance_benchmarks():
    profile = ExecutionProfile(
        circuit_seconds=0.002,
        queue_seconds=1.0,
        cost_per_second=0.5,
        noise_bias=0.001,
        variance=1.0,
        shots=1024,
    )
    policy = SchedulingPolicy(time_weight=1.0, cost_weight=0.5, error_weight=0.5)

    # 1. QWC grouping speedup at 1,000q
    ham_1k = _make_sparse_hamiltonian(1000, 1000, seed=42)
    t_qwc_ref = _median_ms(lambda: _reference_qwc_groups((ham_1k,)))
    t_qwc_fast = _median_ms(lambda: _compute_qwc_groups((ham_1k,)))
    assert t_qwc_fast < t_qwc_ref

    # 2. select_cost O(K log K) vs O(K^2) at K=500
    rng = np.random.default_rng(7)
    costs = [
        ExecutionCost(
            seconds=float(s),
            upper_seconds=float(s * 1.2),
            cost=float(c),
            upper_cost=float(c * 1.2),
            estimated_rmse=float(e),
            shots=1024,
            physical_shots=1024,
            circuit_evaluations=10,
            provider_jobs=1,
            source="declared",
        )
        for s, c, e in zip(
            rng.uniform(1, 100, 500),
            rng.uniform(1, 100, 500),
            rng.uniform(0.001, 0.1, 500),
        )
    ]
    t_sel_ref = _median_ms(lambda: _reference_select_cost(costs, policy))
    t_sel_fast = _median_ms(lambda: select_cost(costs, policy))
    assert t_sel_fast < t_sel_ref / 5.0

    # 3. 10,000q and 1,000,000q circuit resource estimation completes in milliseconds
    c_10k = _make_circuit(10_000, 5_000, seed=11)
    c_1m = _make_circuit(1_000_000, 2_000, seed=12)
    t_10k_cold = _median_ms(
        lambda: estimate_circuit_resources(c_10k), before_each=clear_cost_caches
    )
    t_10k_warm = _median_ms(lambda: estimate_circuit_resources(c_10k))
    t_1m_cold = _median_ms(
        lambda: estimate_circuit_resources(c_1m), before_each=clear_cost_caches
    )
    assert t_10k_cold < 200.0
    assert t_10k_warm < t_10k_cold / 10.0
    assert t_1m_cold < 200.0

    # 4. Warm estimate_cost cache speedup at 10,000q
    ham_10k = _make_sparse_hamiltonian(10_000, 1_500, seed=99)
    req_10k = SchedulingRequest(
        circuits=(c_10k,),
        observables=(ham_10k,),
        task="expectations",
        options=None,
        workload=TrainingWorkload(steps=10, gradient_evaluations=4),
    )
    t_est_cold = _median_ms(
        lambda: estimate_cost(profile, req_10k, policy, exact=False),
        before_each=clear_cost_caches,
    )
    t_est_warm = _median_ms(lambda: estimate_cost(profile, req_10k, policy, exact=False))
    assert t_est_warm < t_est_cold / 10.0
