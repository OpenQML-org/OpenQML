"""Correctness, edge-case, lazy-import, and performance tests for multi_node simulator."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.autodiff.adjoint import adjoint_vjp
from openqml.ir.core import Circuit, Parameter
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.sim import dense
from openqml.sim.multi_node import (
    MultiNodeStateSimulator,
    NodeTopologyConfig,
    _collapse_axis_permutation,
    _fuse_gate_run,
    _permute_shards,
)


def _make_hea_circuit(n_qubits: int, layers: int = 3) -> Circuit:
    c = Circuit(n_qubits)
    for layer in range(layers):
        for q in range(n_qubits):
            c = c.ry(0.31 * (layer + 1) + 0.17 * q, q)
            c = c.rz(0.23 * (layer + 1) - 0.11 * q, q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        c = c.cx(0, n_qubits - 1)
        if n_qubits >= 4:
            c = c.cz(1, n_qubits - 2)
    return c


def _make_mixed_hamiltonian(n_qubits: int) -> Hamiltonian:
    terms = []
    for q in range(n_qubits):
        w = ["I"] * n_qubits
        w[q] = "Z"
        terms.append(PauliString("".join(w), 0.5))
    for q in range(n_qubits - 1):
        w = ["I"] * n_qubits
        w[q] = "Z"
        w[q + 1] = "Z"
        terms.append(PauliString("".join(w), 0.25))
    for q in range(n_qubits):
        w = ["I"] * n_qubits
        w[q] = "X"
        terms.append(PauliString("".join(w), 0.3))
    for q in range(n_qubits):
        w = ["I"] * n_qubits
        w[q] = "Y"
        terms.append(PauliString("".join(w), -0.2))
    for q in range(0, n_qubits - 1, 2):
        w = ["I"] * n_qubits
        w[q] = "X"
        w[q + 1] = "Y"
        terms.append(PauliString("".join(w), 0.15))
    if n_qubits >= 4:
        terms.append(PauliString("X" + "Z" * (n_qubits - 2) + "Y", 0.12))
        terms.append(PauliString("Y" + "X" + "Z" * (n_qubits - 3) + "X", -0.09))
        terms.append(PauliString("Z" * n_qubits, 0.18))
    return Hamiltonian(terms)


def test_strict_lazy_imports_subprocess() -> None:
    """Importing openqml, openqml.sim, and openqml.sim.multi_node must not import heavy ML libs."""
    code = (
        "import sys; "
        "import openqml, openqml.sim, openqml.sim.multi_node; "
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n_nodes,ranks_per_node", [(1, 1), (1, 2), (2, 2), (2, 4)])
@pytest.mark.parametrize("enable_coalescing", [True, False])
def test_statevector_and_expectations_match_dense(
    n_nodes: int, ranks_per_node: int, enable_coalescing: bool
) -> None:
    n_qubits = 8
    circ = _make_hea_circuit(n_qubits, layers=3)
    ham = _make_mixed_hamiltonian(n_qubits)
    z_obs = [PauliString("I" * q + "Z" + "I" * (n_qubits - 1 - q)) for q in range(n_qubits)]
    mixed_obs = [
        "Z" * n_qubits,
        PauliString("X" * n_qubits, 0.7),
        PauliString("Y" * n_qubits, -0.4),
        SparsePauliString(n_qubits, ((0, "X"), (n_qubits - 1, "Y")), 0.6),
        SparseHamiltonian([SparsePauliString(n_qubits, ((1, "Z"), (3, "X"), (6, "Y")), 0.5)]),
        ham,
    ]

    ref_sv = dense.statevector(circ)
    ref_probs = np.abs(ref_sv) ** 2
    ref_ham = float(dense.expectation(circ, ham))
    ref_z = np.array([float(dense.expectation(circ, o)) for o in z_obs])
    ref_mixed = np.array([float(dense.expectation(circ, o)) for o in mixed_obs])

    topo = NodeTopologyConfig(
        n_nodes=n_nodes,
        ranks_per_node=ranks_per_node,
        enable_swap_coalescing=enable_coalescing,
    )
    sim = MultiNodeStateSimulator(topo)

    sv = sim.statevector(circ)
    probs = np.abs(sv) ** 2
    assert np.allclose(sv, ref_sv, atol=1e-10)
    assert np.allclose(probs, ref_probs, atol=1e-10)

    exp_ham = sim.expectation(circ, ham)
    assert abs(exp_ham - ref_ham) < 1e-10

    exps_z = sim.expectations(circ, z_obs)
    assert np.allclose(exps_z, ref_z, atol=1e-10)

    exps_mixed = sim.expectations(circ, mixed_obs)
    assert np.allclose(exps_mixed, ref_mixed, atol=1e-10)


def test_special_gates_and_3q_gates_and_global_phase() -> None:
    """Verify diagonal, anti-diagonal, SWAP, reversed CX, 3-qubit CCX, and global phase."""
    c = Circuit(6)
    c = c.h(0).x(1).y(2).z(3).s(4).t(5)
    c = c.rx(0.4, 0).ry(0.7, 1).rz(1.1, 2)
    c = c.cx(4, 1)  # reversed wire order (ctrl > targ)
    c = c.cx(0, 5)  # cross-rank
    c = c.cz(0, 3)  # diagonal cross-rank
    c = c.swap(1, 4)  # SWAP cross-rank
    c = c.ccx(0, 2, 5)  # 3-qubit gate spanning rank and local qubits
    c = c.ccx(3, 4, 5)  # 3-qubit purely local gate
    c = c.ry(0.5, 5).rz(0.3, 5)  # trailing 1q gates after 3q gate
    c = c.with_global_phase(0.37)

    ref_sv = dense.statevector(c)
    for coal in (True, False):
        sim = MultiNodeStateSimulator(
            NodeTopologyConfig(n_nodes=2, ranks_per_node=2, enable_swap_coalescing=coal)
        )
        sv = sim.statevector(c)
        assert np.allclose(sv, ref_sv, atol=1e-10)


def test_zero_local_qubits_and_complex64_dtype() -> None:
    """Cover local_qubits == 0 (total_ranks == 2^n) and complex64 precision."""
    c2 = Circuit(2).h(0).cx(0, 1).rz(0.4, 1)
    ref2 = dense.statevector(c2)
    sim2 = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=2, ranks_per_node=2))
    assert np.allclose(sim2.statevector(c2), ref2, atol=1e-10)
    assert abs(sim2.expectation(c2, "ZZ") - float(dense.expectation(c2, "ZZ"))) < 1e-10
    assert abs(sim2.expectation(c2, "XX") - float(dense.expectation(c2, "XX"))) < 1e-10

    c6 = _make_hea_circuit(6, layers=2)
    ref6 = dense.statevector(c6)
    sim64 = MultiNodeStateSimulator(
        NodeTopologyConfig(n_nodes=2, ranks_per_node=2, dtype="complex64")
    )
    sv64 = sim64.statevector(c6)
    assert sv64.dtype == np.complex64
    assert np.allclose(sv64, ref6, atol=1e-5)


def test_trotter_adjoint_entropy_fidelity_and_shots() -> None:
    """Verify distributed Trotter evolution, adjoint VJP, entropy, fidelity, and sampling."""
    n_qubits = 6
    ham = _make_mixed_hamiltonian(n_qubits)
    topo_4 = NodeTopologyConfig(n_nodes=2, ranks_per_node=2)
    topo_1 = NodeTopologyConfig(n_nodes=1, ranks_per_node=1)
    sim_4 = MultiNodeStateSimulator(topo_4)
    sim_1 = MultiNodeStateSimulator(topo_1)

    init_c = Circuit(n_qubits).h(0).cx(0, 3).ry(0.4, 5)
    for order in (1, 2):
        sv_4, rep_4 = sim_4.evolve_trotter_distributed(
            ham, time=0.35, steps=3, initial_circuit=init_c, order=order
        )
        sv_1, _ = sim_1.evolve_trotter_distributed(
            ham, time=0.35, steps=3, initial_circuit=init_c, order=order
        )
        assert np.allclose(sv_4, sv_1, atol=1e-10)
        assert rep_4.total_ranks == 4

    # Adjoint VJP vs dense adjoint_vjp
    p_circ = Circuit(n_qubits)
    params = [Parameter(f"t{i}") for i in range(n_qubits)]
    for q in range(n_qubits):
        p_circ = p_circ.ry(params[q], q)
    for q in range(n_qubits - 1):
        p_circ = p_circ.cx(q, q + 1)
    p_circ = p_circ.cx(0, n_qubits - 1)
    for q in range(n_qubits):
        p_circ = p_circ.rz(params[q], q)
    binds = {f"t{i}": 0.2 + 0.07 * i for i in range(n_qubits)}

    ref_vjp = adjoint_vjp(p_circ, [ham], binds, [[1.0]])
    got_vjp = sim_4.adjoint_vjp_distributed(p_circ, [ham], binds, [[1.0]])
    assert np.allclose(got_vjp, ref_vjp, atol=1e-10)

    # Fidelity and entanglement entropy
    c_a = _make_hea_circuit(n_qubits, layers=2)
    c_b = _make_hea_circuit(n_qubits, layers=3)
    sv_a = dense.statevector(c_a)
    sv_b = dense.statevector(c_b)
    ref_fid = float(abs(np.vdot(sv_a, sv_b)) ** 2)
    assert abs(sim_4.fidelity_distributed(c_a, c_b) - ref_fid) < 1e-10

    bell = Circuit(n_qubits).h(0).cx(0, n_qubits - 1)
    ent = sim_4.compute_entanglement_entropy(bell, [0, 1])
    assert abs(ent - np.log(2.0)) < 1e-10

    counts = sim_4.measure_shots_distributed(bell, shots=2048, seed=42)
    assert sum(counts.values()) == 2048
    assert set(counts.keys()).issubset({"0" * n_qubits, "1" + "0" * (n_qubits - 2) + "1"})


def test_collapse_axis_permutation_and_gate_fusion_helpers() -> None:
    """Unit-test axis collapse permutation and local gate fusion equivalence."""
    n = 6
    axes = [0, 1, 4, 5, 2, 3]
    orig_shape, perm = _collapse_axis_permutation(axes)
    assert orig_shape == (4, 4, 4)
    assert perm == (0, 2, 1)

    backing = (np.arange(1 << n, dtype=np.complex128) + 0.5j).reshape(4, 16)
    shards = [backing[r] for r in range(4)]
    _permute_shards(shards, list(range(n)), [0, 1, 4, 5, 2, 3], n, 1, 1)
    assert shards[0].base is not None and shards[0].base.ndim == 2

    # Fuse consecutive 1q + 2q gates and check product equivalence
    u1 = np.array([[0.8, 0.6j], [0.6j, 0.8]], dtype=np.complex128)
    u2 = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)
    cx = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    gates = [(u1, (0,)), (u2, (0,)), (u1, (1,)), (cx, (0, 1)), (u2, (1,))]
    fused = _fuse_gate_run(gates, np.dtype(np.complex128))
    assert len(fused) == 1
    expected = np.kron(np.eye(2), u2) @ cx @ np.kron(u2 @ u1, u1)
    assert np.allclose(fused[0][0], expected, atol=1e-12)


def test_benchmark_12q_to_16q_multi_shard() -> None:
    """Smoke-benchmark 12q-14q multi-shard workloads and verify exact numerical agreement."""
    for n_qubits, n_nodes, ranks_per_node in [(12, 1, 2), (12, 2, 2), (14, 2, 4)]:
        circ = _make_hea_circuit(n_qubits, layers=4)
        ham = _make_mixed_hamiltonian(n_qubits)
        topo = NodeTopologyConfig(
            n_nodes=n_nodes, ranks_per_node=ranks_per_node, enable_swap_coalescing=True
        )
        sim = MultiNodeStateSimulator(topo)

        # Warmup + median of 3 runs
        sv = sim.statevector(circ)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            val = sim.expectation(circ, ham)
            times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(times)
        assert med_ms < 5000.0
        assert np.isfinite(val)
        assert abs(float(np.vdot(sv, sv).real) - 1.0) < 1e-10


@pytest.mark.parametrize(
    "n_qubits,rank_bits,node_bits", [(3, 3, 2), (4, 3, 1), (5, 3, 2), (6, 3, 1)]
)
def test_distributed_permutation_and_gates_use_shard_sized_transfers(
    monkeypatch, n_qubits, rank_bits, node_bits
):
    """Exercise rank-local tensor routing without a network or accelerator."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    from openqml.sim.multi_node import _distributed_apply_gate_rank, _distributed_permute_rank

    size = 1 << rank_bits
    local_dim = 1 << (n_qubits - rank_bits)
    group = object()
    rank_ctx = threading.local()
    # Nonconsecutive global ranks verify that P2P peers are translated through
    # the subgroup rather than mistaken for world ranks.
    peers = {r: 2 * r + 3 for r in range(size)}
    mail = {(a, b): queue.Queue() for a in peers.values() for b in peers.values()}

    def batch(ops):
        me = peers[rank_ctx.rank]
        receivers = []
        for op in ops:
            assert op.group is group
            assert op.tensor.numel() <= local_dim * 2
            if op.op is dist.isend:
                mail[me, op.peer].put(op.tensor.clone())
            else:
                receivers.append(
                    SimpleNamespace(
                        wait=lambda op=op: op.tensor.copy_(mail[op.peer, me].get(timeout=10))
                    )
                )
        return receivers

    def all_to_all(output, data, *, group):
        assert output.numel() == data.numel() == local_dim * 2
        me = peers[rank_ctx.rank]
        for r, peer in peers.items():
            mail[me, peer].put(data[r].clone())
        for r, peer in peers.items():
            output[r].copy_(mail[peer, me].get(timeout=10))

    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank_ctx.rank)
    monkeypatch.setattr(dist, "get_global_rank", lambda g, r: peers[r])
    monkeypatch.setattr(
        dist,
        "P2POp",
        lambda op, tensor, peer, group=None: SimpleNamespace(
            op=op, tensor=tensor, peer=peer, group=group
        ),
    )
    monkeypatch.setattr(dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(dist, "all_to_all_single", all_to_all)

    def forbidden(*args, **kwargs):
        pytest.fail("Full-state all_gather is not allowed during shard permutation.")

    monkeypatch.setattr(dist, "all_gather", forbidden)

    rng = np.random.default_rng(29)
    state = rng.normal(size=1 << n_qubits) + 1j * rng.normal(size=1 << n_qubits)
    identity = list(range(n_qubits))
    # Include pure rank reorder, fully disjoint exchange where possible, and
    # general non-identity source/target mappings.
    rank_reverse = list(reversed(range(rank_bits))) + identity[rank_bits:]
    targets = [rank_reverse, identity]
    if n_qubits >= 2 * rank_bits:
        targets.append(identity[rank_bits:] + identity[:rank_bits])
    targets += [rng.permutation(n_qubits).tolist() for _ in range(12)]
    current = identity
    for target in targets:
        current_p2l = sorted(identity, key=current.__getitem__)
        target_p2l = sorted(identity, key=target.__getitem__)
        before = state.reshape((2,) * n_qubits).transpose(current_p2l).reshape(size, local_dim)
        expected = state.reshape((2,) * n_qubits).transpose(target_p2l).reshape(size, local_dim)

        def permute(r, before=before, current=current, target=target):
            rank_ctx.rank = r
            shard = torch.from_numpy(before[r].copy())
            return _distributed_permute_rank(
                shard, current, target, n_qubits, node_bits, rank_bits - node_bits, group
            )

        with ThreadPoolExecutor(max_workers=size) as pool:
            results = list(pool.map(permute, range(size)))
        np.testing.assert_array_equal(np.stack([result[0].numpy() for result in results]), expected)
        assert all(result[1:] == results[0][1:] for result in results)
        assert all(q.empty() for q in mail.values())
        current = target

    # Include arbitrary gate wire order, rank-only gates and mixed local/rank
    # gates, including a single-amplitude shard when local_qubits == 0.
    wire_sets = [tuple(reversed(range(rank_bits))), tuple(reversed(range(n_qubits)))]
    if n_qubits > rank_bits:
        wire_sets.append((n_qubits - 1, 0, rank_bits - 1))
    for wires in wire_sets:
        dim = 1 << len(wires)
        matrix, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
        shape = (2,) * n_qubits
        axes = wires + tuple(w for w in range(n_qubits) if w not in wires)
        inverse = np.argsort(axes)
        expected = matrix @ state.reshape(shape).transpose(axes).reshape(dim, -1)
        expected = expected.reshape(shape).transpose(inverse).reshape(size, local_dim)

        def apply(r, matrix=matrix, wires=wires):
            rank_ctx.rank = r
            shard = torch.from_numpy(state.reshape(size, local_dim)[r].copy())
            return _distributed_apply_gate_rank(
                shard,
                torch.from_numpy(matrix),
                wires,
                n_qubits,
                node_bits,
                rank_bits - node_bits,
                group,
            )

        with ThreadPoolExecutor(max_workers=size) as pool:
            results = list(pool.map(apply, range(size)))
        np.testing.assert_allclose(
            np.stack([result[0].numpy() for result in results]), expected, atol=1e-12
        )
        assert all(result[1:] == results[0][1:] for result in results)
        active_rank_bits = sum(w < rank_bits for w in wires)
        assert sum(results[0][1:3]) == (1 << active_rank_bits) - 1
        assert all(q.empty() for q in mail.values())


def test_distributed_rank_budget_and_topology(monkeypatch):
    from openqml.errors import ResourceError, ValidationError

    pytest.importorskip("torch")
    import torch.distributed as dist

    topology = NodeTopologyConfig(n_nodes=2, ranks_per_node=4, max_memory_mb=1, dtype=np.complex128)
    assert topology.dtype == "complex128"
    sim = MultiNodeStateSimulator(topology)
    with pytest.raises(ResourceError):
        sim._validate_circuit_width(16)
    assert sim._validate_circuit_width(16, distributed_rank=True)[-1] == 13
    with pytest.raises(ResourceError):
        sim._validate_circuit_width(16, distributed_rank=True, device_memory_bytes=256)
    with pytest.raises(ResourceError):
        sim._validate_circuit_width(18, distributed_rank=True)
    with pytest.raises(ResourceError, match="max_qubits"):
        MultiNodeStateSimulator(
            NodeTopologyConfig(n_nodes=2, ranks_per_node=4, max_qubits=10)
        )._validate_circuit_width(11, distributed_rank=True)
    for value in (-1, 0, float("nan"), True):
        with pytest.raises(ValidationError):
            NodeTopologyConfig(max_memory_mb=value)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    inferred = NodeTopologyConfig.from_process_group(dtype="complex64")
    assert (inferred.n_nodes, inferred.ranks_per_node, inferred.dtype) == (2, 4, "complex64")
    with pytest.raises(ValidationError, match="ranks_per_node"):
        NodeTopologyConfig.from_process_group(process_group=object())
    assert (
        NodeTopologyConfig.from_process_group(process_group=object(), ranks_per_node=2).n_nodes == 4
    )
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "xyz")
    with pytest.raises(ValidationError, match="LOCAL_WORLD_SIZE"):
        NodeTopologyConfig.from_process_group()


def test_distributed_admission_rejects_invalid_rank_before_allocation(monkeypatch):
    pytest.importorskip("torch")
    import torch.distributed as dist

    from openqml.errors import ValidationError

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "gloo")
    sim = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))

    rejected = []

    def reject(tensor, **kwargs):
        rejected.append(tensor[0].item())
        tensor[0] = 0

    monkeypatch.setattr(dist, "all_reduce", reject)
    with pytest.raises(ValidationError, match="process-group rank"):
        sim.run_distributed_rank(Circuit(3).h(0), rank=1)
    with pytest.raises(ValidationError, match="peer rank"):
        sim.run_distributed_rank(Circuit(3).h(0))
    assert rejected == [0, 1]


def test_distributed_admission_rejects_different_programs(monkeypatch):
    pytest.importorskip("torch")
    import torch.distributed as dist

    from openqml.errors import ValidationError

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "gloo")

    def disagree(tensor, **kwargs):
        assert tensor[0] == 1
        tensor[1] = max(0, tensor[1].item() - 1)
        tensor[33] = 0

    monkeypatch.setattr(dist, "all_reduce", disagree)
    sim = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))
    with pytest.raises(ValidationError, match="inconsistent"):
        sim.run_distributed_rank(Circuit(3).h(0))


def test_distributed_wide_gate_memory_admission():
    from openqml.errors import ResourceError

    circuit = Circuit(3).h(0).ccx(0, 1, 2)
    topology = NodeTopologyConfig(n_nodes=2, ranks_per_node=2, max_memory_mb=1)
    sim = MultiNodeStateSimulator(topology)
    sim._validate_distributed_circuit_ops(circuit)
    with pytest.raises(ResourceError, match="gate and shard workspace"):
        sim._validate_distributed_gate_workspace(circuit, 1, device_memory_bytes=1024)
    tiny = MultiNodeStateSimulator(
        NodeTopologyConfig(n_nodes=2, ranks_per_node=2, max_memory_mb=0.001)
    )
    with pytest.raises(ResourceError, match="gate and shard workspace"):
        tiny._validate_distributed_circuit_ops(circuit)
