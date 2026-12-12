"""Correctness and performance tests for the runtime scheduler."""

import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
import weakref

import numpy as np
import pytest

import openqml as oq
from openqml.errors import BackendError, ConversionError, ResourceError, ValidationError
from openqml.ir import compiler, core
from openqml.ir.core import UNITARY_GATES, Circuit, Operation
from openqml.runtime import scheduler as sched
from openqml.runtime.backends import BackendCapabilities, ExecutionOptions
from openqml.runtime.costs import (
    ExecutionProfile,
    SchedulingPolicy,
    SchedulingRequest,
    TrainingWorkload,
)


def _make_circuit(n_qubits, n_gates, seed=0):
    rng = np.random.default_rng(seed)
    ops = []
    for i in range(n_gates):
        rem = i % 3
        if rem == 0:
            q0 = int(rng.integers(0, n_qubits - 1))
            ops.append(Operation("cx", (q0, q0 + 1)))
        elif rem == 1:
            q0 = int(rng.integers(0, n_qubits))
            ops.append(Operation("ry", (q0,), (float(rng.uniform(-3.14, 3.14)),)))
        else:
            q0 = int(rng.integers(0, n_qubits))
            ops.append(Operation("rz", (q0,), (float(rng.uniform(-3.14, 3.14)),)))
    return Circuit(n_qubits, tuple(ops))


def _reference_feedback_key(device, request, shots, *, rows=None):
    width = max((c.num_qubits for c in request.circuits), default=0)
    digest = hashlib.sha256()
    topologies = set()
    for circuit in request.circuits:
        topology = hashlib.sha256()
        for path, op in circuit.walk_operations():
            topology.update(
                repr((path, op.name, op.qubits, op.clbits, len(op.params), op.condition)).encode()
            )
        topologies.add(topology.digest())
    for topology in sorted(topologies):
        digest.update(topology)
    digest.update(repr(request.observables).encode())
    if rows is None:
        rows = max(len(request.circuits), request.workload.batch_size or 0)
    return device.name, request.task, width, digest.hexdigest(), rows.bit_length(), shots


class _StubBackend:
    def __init__(
        self,
        name,
        *,
        device_type="GPU",
        gates=None,
        max_qubits=64,
        exact=False,
        mid_circuit_measurements=False,
        measurement_expectations=False,
        classical_control=False,
    ):
        self.name = name
        self.capabilities = BackendCapabilities(
            gates=gates or frozenset({"rx", "rz", "cx", "h", "x"}),
            max_qubits=max_qubits,
            native_expectations=True,
            native_sampling=True,
            device_type=device_type,
            exact_expectations=exact,
            sparse_observables=True,
            mid_circuit_measurements=mid_circuit_measurements,
            measurement_expectations=measurement_expectations,
            classical_control=classical_control,
        )

    def is_available(self):
        return True

    def expectations_batch(self, circuits, observables, *, options):
        return np.zeros((len(circuits), len(observables)), dtype=float)

    def sample_batch(self, circuits, shots, *, options):
        return [{"0" * c.num_qubits: shots} for c in circuits]

    def run(self, circuit, *, options):
        state = np.zeros(1 << circuit.num_qubits, dtype=complex)
        state[0] = 1.0
        return state

    def with_shots(self, shots):
        return self


def test_strict_lazy_imports():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.runtime\n"
        "import openqml.runtime.scheduler\n"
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


def test_basis_expansion_table_matches_decompose_exhaustively():
    gate_circuits = {}
    for gate in sorted(UNITARY_GATES):
        if gate == "unitary":
            gate_circuits["unitary:1"] = Circuit(
                1, (Operation("unitary", (0,), matrix=np.eye(2, dtype=complex)),)
            )
            gate_circuits["unitary:multi"] = Circuit(
                2, (Operation("unitary", (0, 1), matrix=np.eye(4, dtype=complex)),)
            )
        elif gate in ("ccx", "cswap"):
            gate_circuits[gate] = Circuit(3, (Operation(gate, (0, 1, 2)),))
        elif gate in ("cx", "cy", "cz", "swap", "ch", "iswap"):
            gate_circuits[gate] = Circuit(2, (Operation(gate, (0, 1)),))
        elif gate in ("rxx", "ryy", "rzz", "crx", "cry", "crz", "cp"):
            gate_circuits[gate] = Circuit(2, (Operation(gate, (0, 1), (0.25,)),))
        elif gate == "u":
            gate_circuits[gate] = Circuit(1, (Operation(gate, (0,), (0.1, 0.2, 0.3)),))
        elif gate in ("rx", "ry", "rz", "p"):
            gate_circuits[gate] = Circuit(1, (Operation(gate, (0,), (0.25,)),))
        else:
            gate_circuits[gate] = Circuit(1, (Operation(gate, (0,)),))

    bases = [
        compiler.PORTABLE_BASIS,
        frozenset({"u", "cx"}),
        frozenset({"u", "cz"}),
        frozenset({"rx", "rz", "cx"}),
        frozenset({"ry", "rz", "cx"}),
        frozenset({"ry", "p", "cx"}),
        frozenset({"rx", "p", "cz"}),
        frozenset({"rz", "sx", "cx", "x"}),
        frozenset({"h", "t", "cx"}),
        frozenset({"cx"}),
        frozenset({"u"}),
        frozenset({"unitary", "cx"}),
        UNITARY_GATES,
    ]

    for basis in bases:
        table = sched._basis_expansion_table(basis)
        for key, circuit in gate_circuits.items():
            summary = sched._get_circuit_summary(circuit)
            fast_ok = sched._is_decomposable_fast(summary, basis, UNITARY_GATES)
            try:
                decomposed = compiler.decompose(circuit, basis=basis)
                actual_count = len(decomposed.operations)
                actual_ok = True
            except ConversionError:
                actual_count = None
                actual_ok = False
            assert table[key] == actual_count, (basis, key)
            assert fast_ok == actual_ok, (basis, key)


def test_feedback_key_exact_equivalence_flat_and_nested():
    dev = _StubBackend("qpu_ref", device_type="QPU")

    # Flat large circuit
    c_flat = _make_circuit(20, 1500, seed=7)
    obs_20 = (oq.SparsePauliString(20, {0: "Z"}),)
    req_flat = SchedulingRequest(
        (c_flat,), obs_20, "expectations", ExecutionOptions(), TrainingWorkload(), 1024
    )
    sched._CIRCUIT_SUMMARY_CACHE.clear()
    k_cold = sched._feedback_key(dev, req_flat, 1024)
    k_warm = sched._feedback_key(dev, req_flat, 1024)
    k_ref = _reference_feedback_key(dev, req_flat, 1024)
    assert k_cold == k_ref
    assert k_warm == k_ref

    # Circuit with measurements and classical control-flow block
    branch_true = Circuit(2, (Operation("x", (1,)),), num_clbits=2)
    branch_false = Circuit(2, (Operation("z", (1,)),), num_clbits=2)
    c_nested = (
        Circuit(2, num_clbits=2)
        .h(0)
        .measure(0, 0)
        .if_else(core.ClassicalCondition((0,), 1), branch_true, branch_false)
    )
    obs_2 = (oq.PauliString("ZZ"),)
    req_nested = SchedulingRequest(
        (c_nested, c_nested),
        obs_2,
        "expectations",
        ExecutionOptions(),
        TrainingWorkload(batch_size=8),
        512,
    )
    assert sched._feedback_key(dev, req_nested, 512) == _reference_feedback_key(
        dev, req_nested, 512
    )
    assert sched._feedback_key(dev, req_nested, 512, rows=16) == _reference_feedback_key(
        dev, req_nested, 512, rows=16
    )


def test_plan_error_precedence_and_mixed_effects():
    pb = sched.PriorityBackend()
    c_bad_gate = Circuit(2, (Operation("ry", (0,), (0.5,)),))
    c_too_wide = Circuit(10, (Operation("x", (0,)),))
    c_measured = Circuit(2, (Operation("h", (0,)), Operation("measure", (0,), clbits=(0,))), num_clbits=1)

    # First failing circuit determines the rejection reason
    dev_strict = _StubBackend(
        "gpu_strict", device_type="GPU", gates=frozenset({"x", "cx"}), max_qubits=4
    )
    with pytest.raises(ResourceError, match="cannot be expressed in this basis"):
        pb.plan(
            [c_bad_gate, c_too_wide],
            task="expectations",
            observables=(),
            native_candidates=[dev_strict],
            allowed_devices={"GPU"},
        )

    with pytest.raises(ResourceError, match="physical width"):
        pb.plan(
            [c_too_wide, c_bad_gate],
            task="expectations",
            observables=(),
            native_candidates=[dev_strict],
            allowed_devices={"GPU"},
        )

    # Statevector rejects circuits with effects
    dev_sv = _StubBackend("gpu_sv", device_type="GPU", gates=UNITARY_GATES)
    with pytest.raises(ResourceError, match="pure output state"):
        pb.plan(
            [c_measured],
            task="statevector",
            native_candidates=[dev_sv],
            allowed_devices={"GPU"},
        )


def test_qpu_backend_capabilities_cache_tracks_updates_and_sample_validation():
    raw = _StubBackend("qpu_dyn", device_type="CPU", gates=UNITARY_GATES)
    qpu = sched.QPUBackend(raw)
    caps1 = qpu.capabilities
    caps2 = qpu.capabilities
    assert caps1 is caps2
    assert caps1.device_type == "QPU"

    # Replacing underlying capabilities invalidates cached view
    raw.capabilities = BackendCapabilities(
        gates=frozenset({"h", "cx"}),
        max_qubits=8,
        native_sampling=True,
        device_type="CPU",
    )
    caps3 = qpu.capabilities
    assert caps3 is not caps1
    assert caps3.max_qubits == 8
    assert caps3.device_type == "QPU"

    # sample_batch validation fast path and error paths
    c4 = Circuit(4)
    valid = qpu._validate_sync_result(
        "sample_batch",
        [{"0000": 60, "1010": 40}],
        ([c4], 100),
        {},
    )
    assert valid == [{"0000": 60, "1010": 40}]

    with pytest.raises(BackendError, match="invalid measurement bitstring"):
        qpu._validate_sync_result("sample_batch", [{"0020": 100}], ([c4], 100), {})

    with pytest.raises(BackendError, match="invalid shot count"):
        qpu._validate_sync_result("sample_batch", [{"0000": True}], ([c4], 1), {})

    with pytest.raises(BackendError, match="invalid shot count"):
        qpu._validate_sync_result("sample_batch", [{"0000": -1}], ([c4], 1), {})

    with pytest.raises(BackendError, match="total shots"):
        qpu._validate_sync_result("sample_batch", [{"0000": 50}], ([c4], 100), {})


def test_dispatch_plan_to_dict_copies_estimates_and_is_json_serializable():
    devs = [_StubBackend(f"gpu_d{i}", device_type="GPU") for i in range(2)]
    profiles = {
        f"gpu_d{i}": ExecutionProfile(
            circuit_seconds=0.002 * (i + 1),
            cost_per_second=0.05,
            noise_bias=0.01,
            queue_seconds=0.0,
        )
        for i in range(2)
    }
    cab = sched.CostAwareBackend(profiles=profiles)
    c = _make_circuit(4, 20, seed=3)
    plan = cab.plan(
        [c],
        task="expectations",
        observables=(oq.SparsePauliString(4, {0: "Z"}),),
        native_candidates=devs,
        allowed_devices={"GPU"},
    )
    d1 = plan.to_dict()
    json.dumps(d1)
    d1["candidates"][0]["estimate"]["seconds"] = -999.0
    d2 = plan.to_dict()
    assert d2["candidates"][0]["estimate"]["seconds"] != -999.0


def test_circuit_summary_cache_evicts_on_gc():
    c = _make_circuit(6, 50, seed=99)
    cid = id(c)
    ref = weakref.ref(c)
    sched._get_circuit_summary(c)
    assert cid in sched._CIRCUIT_SUMMARY_CACHE
    del c
    gc.collect()
    assert ref() is None
    assert cid not in sched._CIRCUIT_SUMMARY_CACHE


def test_perf_scheduler_large_circuit_and_batch_dispatch():
    c_large = _make_circuit(24, 3000, seed=11)
    obs_24 = (oq.SparsePauliString(24, {0: "Z"}),)
    base_10 = [_make_circuit(16, 100, seed=i) for i in range(10)]
    batch_200 = [base_10[i % 10] for i in range(200)]
    obs_16 = (oq.SparsePauliString(16, {0: "Z"}),)

    native_devs = [
        _StubBackend(f"gpu_perf_{i}", device_type="GPU", gates=frozenset({"rx", "rz", "cx", "h", "x"}))
        for i in range(4)
    ]
    profiles = {
        f"gpu_perf_{i}": ExecutionProfile(
            circuit_seconds=0.001 * (i + 1),
            cost_per_second=0.01 * (i + 1),
            noise_bias=0.01,
            queue_seconds=0.1,
        )
        for i in range(4)
    }
    cab = sched.CostAwareBackend(
        profiles=profiles,
        policy=SchedulingPolicy(time_weight=0.5, cost_weight=0.5),
        workload=TrainingWorkload(batch_size=200, execution_batches=(50, 50, 50, 50)),
    )

    # Measure cold-cache planning latency across 3 runs
    cold_large = []
    for _ in range(3):
        sched._CIRCUIT_SUMMARY_CACHE.clear()
        t0 = time.perf_counter()
        plan = cab.plan(
            [c_large],
            task="expectations",
            observables=obs_24,
            native_candidates=native_devs,
            allowed_devices={"GPU"},
        )
        cold_large.append((time.perf_counter() - t0) * 1000)
        assert plan.backend == "gpu_perf_0"

    cold_batch = []
    for _ in range(3):
        sched._CIRCUIT_SUMMARY_CACHE.clear()
        t0 = time.perf_counter()
        plan = cab.plan(
            batch_200,
            task="expectations",
            observables=obs_16,
            native_candidates=native_devs,
            allowed_devices={"GPU"},
        )
        cold_batch.append((time.perf_counter() - t0) * 1000)
        assert plan.backend == "gpu_perf_0"

    # Both cold-cache large circuit and 200-circuit 4-device batch must complete well under 50 ms
    assert statistics.median(cold_large) < 50.0
    assert statistics.median(cold_batch) < 50.0
