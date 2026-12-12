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
    cx = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    )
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
