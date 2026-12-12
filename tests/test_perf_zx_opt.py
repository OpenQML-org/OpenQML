"""Correctness and performance tests for ZX-calculus and phase-polynomial optimization."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit, Operation
from openqml.ir.parameters import Parameter
from openqml.ir.zx_opt import (
    ZXGraph,
    ZXOptimizationResult,
    _invert_f2,
    _pmh_synthesize_linear,
    optimize_zx,
    synthesize_phase_polynomial,
)
from openqml.sim.dense import statevector


def _circuit_unitary(circuit: Circuit) -> np.ndarray:
    n = circuit.num_qubits
    dim = 1 << n
    unitary = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        prep = tuple(Operation("x", (q,)) for q in range(n) if (col >> (n - 1 - q)) & 1)
        full = Circuit(n, operations=prep + circuit.operations, global_phase=circuit.global_phase)
        unitary[:, col] = statevector(full)
    return unitary


def _assert_unitary_equal(
    c1: Circuit,
    c2: Circuit,
    *,
    up_to_global_phase: bool = False,
    atol: float = 1e-9,
) -> None:
    u1 = _circuit_unitary(c1)
    u2 = _circuit_unitary(c2)
    if up_to_global_phase:
        idx = np.unravel_index(np.argmax(np.abs(u1)), u1.shape)
        phase = u1[idx] / u2[idx]
        diff = float(np.max(np.abs(u1 - phase * u2)))
    else:
        diff = float(np.max(np.abs(u1 - u2)))
    assert diff < atol, f"Unitary mismatch: max abs diff = {diff:.3e}"


def _random_gln(n: int, rng: np.random.Generator) -> np.ndarray:
    mat = np.eye(n, dtype=np.uint8)
    if n <= 1:
        return mat
    for _ in range(4 * n):
        i, j = rng.choice(n, size=2, replace=False)
        mat[j] ^= mat[i]
    return mat


def _apply_cnot_list(n: int, cnots: list[tuple[int, int]]) -> np.ndarray:
    mat = np.eye(n, dtype=np.uint8)
    for ctrl, tgt in cnots:
        mat[tgt] ^= mat[ctrl]
    return mat


def test_lazy_imports_fresh_subprocess() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.ir, openqml.ir.zx_opt; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported forbidden modules: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n", [1, 4, 16, 32, 64, 72])
def test_bitpacked_invert_f2_exact(n: int) -> None:
    rng = np.random.default_rng(1000 + n)
    mat = _random_gln(n, rng)
    inv = _invert_f2(mat)
    assert inv.shape == (n, n)
    assert inv.dtype == np.uint8
    prod = (mat.astype(np.int64) @ inv.astype(np.int64)) & 1
    assert np.array_equal(prod, np.eye(n, dtype=np.int64))


def test_invert_f2_singular_raises() -> None:
    singular = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
    with pytest.raises(ValidationError):
        _invert_f2(singular)


@pytest.mark.parametrize("n", [2, 5, 12, 24, 64, 72])
def test_pmh_synthesize_linear_exact(n: int) -> None:
    rng = np.random.default_rng(2000 + n)
    target = _random_gln(n, rng)
    cnots = _pmh_synthesize_linear(target)
    reconstructed = _apply_cnot_list(n, cnots)
    assert np.array_equal(reconstructed, target)


def test_pmh_synthesize_linear_singular_raises() -> None:
    singular = np.array([[1, 1], [1, 1]], dtype=np.uint8)
    with pytest.raises(ValidationError):
        _pmh_synthesize_linear(singular)


@pytest.mark.parametrize("seed", range(10))
def test_synthesize_phase_polynomial_exact_unitary(seed: int) -> None:
    rng = np.random.default_rng(3000 + seed)
    n = int(rng.integers(2, 5))
    target_a = _random_gln(n, rng)
    num_parities = int(rng.integers(2, min(1 << n, 12)))
    masks = rng.choice(range(1, 1 << n), size=num_parities, replace=False)
    angle_pool = [
        math.pi / 4,
        -math.pi / 4,
        math.pi / 2,
        -math.pi / 2,
        math.pi,
        -math.pi,
        0.37,
        -1.19,
        2.5 * math.pi,
    ]
    parities = {int(m): float(rng.choice(angle_pool)) for m in masks}

    synth = synthesize_phase_polynomial(parities, target_a, num_qubits=n)

    # Build reference unitary directly from U|x> = exp(-i/2 * sum theta_y (x.y mod 2)) |A x>
    # Note OpenQML qubit 0 is MSB in statevector indexing.
    dim = 1 << n
    ref = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        bits = np.array([(col >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.uint8)
        phase_acc = 0.0
        for mask, theta in parities.items():
            parity = 0
            for q in range(n):
                if (mask >> q) & 1:
                    parity ^= int(bits[q])
            if parity:
                phase_acc += 0.5 * theta
            else:
                phase_acc -= 0.5 * theta
        out_bits = (target_a @ bits) & 1
        row = 0
        for q in range(n):
            row = (row << 1) | int(out_bits[q])
        ref[row, col] = np.exp(1j * phase_acc)

    actual = _circuit_unitary(synth)
    idx = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    rel = ref[idx] / actual[idx]
    assert float(np.max(np.abs(ref - rel * actual))) < 1e-9


def test_synthesize_phase_polynomial_validation() -> None:
    with pytest.raises(ValidationError):
        synthesize_phase_polynomial({1: 0.5}, np.eye(2, dtype=np.uint8), num_qubits=3)
    with pytest.raises(ValidationError):
        synthesize_phase_polynomial({4: 0.5}, np.eye(2, dtype=np.uint8), num_qubits=2)


@pytest.mark.parametrize("seed", range(20))
def test_optimize_zx_exact_global_phase_equivalence(seed: int) -> None:
    rng = np.random.default_rng(4000 + seed)
    n = int(rng.integers(2, 5))
    depth = int(rng.integers(12, 36))
    ops: list[Operation] = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.30:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(Operation("cx", (int(c), int(t))))
        elif r < 0.45:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(Operation("cz", (int(c), int(t))))
        elif r < 0.65:
            q = int(rng.integers(0, n))
            g = str(rng.choice(["h", "x", "z", "s", "sdg", "t", "tdg"]))
            ops.append(Operation(g, (q,)))
        else:
            q = int(rng.integers(0, n))
            g = str(rng.choice(["rx", "ry", "rz", "p"]))
            ang = float(
                rng.choice([math.pi / 4, -math.pi / 4, math.pi / 2, math.pi, 0.31, -0.97, 2.25 * math.pi])
            )
            ops.append(Operation(g, (q,), (ang,)))
    circ = Circuit(n, operations=tuple(ops))

    res_full = optimize_zx(circ, strategy="full_reduce")
    res_poly = optimize_zx(circ, strategy="phase_poly")
    assert isinstance(res_full, ZXOptimizationResult)
    assert isinstance(res_poly, ZXOptimizationResult)
    _assert_unitary_equal(circ, res_full.circuit, up_to_global_phase=False)
    _assert_unitary_equal(circ, res_poly.circuit, up_to_global_phase=False)


def test_optimize_zx_nonadjacent_dag_reduction_and_t_fusion() -> None:
    # Interleaved gates on disjoint wires should still cancel/rewrite via DAG frontier
    circ = (
        Circuit(3)
        .h(0)
        .h(1)
        .rx(0.4, 0)
        .cz(1, 2)
        .h(0)
        .h(1)
        .t(0)
        .t(0)
        .cx(0, 1)
        .cx(0, 1)
    )
    res = optimize_zx(circ, strategy="full_reduce")
    _assert_unitary_equal(circ, res.circuit, up_to_global_phase=False)
    assert res.rewrites_applied >= 3
    assert res.t_count_delta <= -2
    assert len(res.circuit.operations) < len(circ.operations)


def test_optimize_zx_preserves_symbolic_and_non_unitary_boundaries() -> None:
    theta = Parameter("theta")
    circ = (
        Circuit(2, num_clbits=2)
        .h(0)
        .h(0)
        .rz(theta, 0)
        .cx(0, 1)
        .t(1)
        .t(1)
        .measure(0, 0)
        .cx(0, 1)
        .cx(0, 1)
    )
    res = optimize_zx(circ, strategy="full_reduce")
    names = [op.name for op in res.circuit.operations]
    assert "measure" in names
    assert "rz" in names
    assert res.rewrites_applied >= 2
    assert len(res.circuit.operations) < len(circ.operations)


@pytest.mark.parametrize("seed", range(25))
def test_zx_graph_simplify_and_extract_unitary_equivalence(seed: int) -> None:
    rng = np.random.default_rng(5000 + seed)
    n = int(rng.integers(2, 5))
    depth = int(rng.integers(8, 22))
    ops: list[Operation] = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.30:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(Operation("cx", (int(c), int(t))))
        elif r < 0.45:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(Operation("cz", (int(c), int(t))))
        elif r < 0.70:
            q = int(rng.integers(0, n))
            g = str(rng.choice(["h", "x", "z", "s", "sdg", "t", "tdg"]))
            ops.append(Operation(g, (q,)))
        else:
            q = int(rng.integers(0, n))
            g = str(rng.choice(["rx", "rz", "p"]))
            ang = float(rng.choice([math.pi / 4, -math.pi / 4, math.pi / 2, math.pi, 0.41, -0.83]))
            ops.append(Operation(g, (q,), (ang,)))
    circ = Circuit(n, operations=tuple(ops))
    graph = ZXGraph.from_circuit(circ)
    extracted_raw = graph.extract_circuit()
    _assert_unitary_equal(circ, extracted_raw, up_to_global_phase=True)

    graph.clifford_simplify()
    extracted_opt = graph.extract_circuit()
    _assert_unitary_equal(circ, extracted_opt, up_to_global_phase=True)


def test_zx_graph_bitmask_local_complement_and_pivot_mechanics() -> None:
    # Construct a star graph around center spider u with phase +pi/2 and verify O(deg) LC toggle
    g = ZXGraph(0)
    u = g.add_vertex(phase=math.pi / 2)
    leaves = [g.add_vertex(phase=0.0) for _ in range(5)]
    for v in leaves:
        g.add_edge(u, v, hadamard=True)

    assert g.local_complement(u) is True
    assert not (g.alive_mask & (1 << u))
    # All 5 leaves should now form a K_5 clique with phase -pi/2 each
    full_mask = sum(1 << v for v in leaves)
    for v in leaves:
        assert g.had_adj[v] == (full_mask ^ (1 << v))
        assert math.isclose(g.phases[v], -math.pi / 2, abs_tol=1e-11)

    # Construct a bipartite pivot pair (p1, p2) and verify O(deg) bipartite toggle
    g2 = ZXGraph(0)
    p1 = g2.add_vertex(phase=0.0)
    p2 = g2.add_vertex(phase=math.pi)
    g2.add_edge(p1, p2, hadamard=True)
    a_nodes = [g2.add_vertex(phase=0.0) for _ in range(3)]
    b_nodes = [g2.add_vertex(phase=0.0) for _ in range(3)]
    for a in a_nodes:
        g2.add_edge(p1, a, hadamard=True)
    for b in b_nodes:
        g2.add_edge(p2, b, hadamard=True)

    assert g2.pivot(p1, p2) is True
    assert not (g2.alive_mask & ((1 << p1) | (1 << p2)))
    b_mask = sum(1 << b for b in b_nodes)
    a_mask = sum(1 << a for a in a_nodes)
    for a in a_nodes:
        assert g2.had_adj[a] == b_mask
        assert math.isclose(abs(g2.phases[a]), math.pi, abs_tol=1e-11)
    for b in b_nodes:
        assert g2.had_adj[b] == a_mask
        assert math.isclose(g2.phases[b], 0.0, abs_tol=1e-11)


def test_zx_graph_phase_gadget_fusion() -> None:
    g = ZXGraph(0)
    targets = [g.add_vertex(phase=0.0) for _ in range(4)]
    # Two phase gadgets targeting the exact same 4-vertex mask
    a1 = g.add_vertex(phase=0.0)
    l1 = g.add_vertex(phase=math.pi / 4)
    g.add_edge(a1, l1, hadamard=True)
    for t in targets:
        g.add_edge(a1, t, hadamard=True)

    a2 = g.add_vertex(phase=0.0)
    l2 = g.add_vertex(phase=math.pi / 4)
    g.add_edge(a2, l2, hadamard=True)
    for t in targets:
        g.add_edge(a2, t, hadamard=True)

    fused = g.fuse_phase_gadgets()
    assert fused == 1
    assert math.isclose(g.phases[l1], math.pi / 2, abs_tol=1e-11)
    assert not (g.alive_mask & ((1 << l2) | (1 << a2)))


def test_perf_zx_optimization_workloads() -> None:
    rng = np.random.default_rng(777)

    # 1. 16-qubit phase-polynomial synthesis with 120 parities
    n, m = 16, 120
    mat = _random_gln(n, rng)
    masks = rng.choice(range(1, 1 << n), size=m, replace=False)
    parities = {int(k): float(rng.choice([math.pi / 4, -math.pi / 4, 0.3, -0.9])) for k in masks}
    t0 = time.perf_counter()
    synth = synthesize_phase_polynomial(parities, mat, num_qubits=n)
    dt_synth = time.perf_counter() - t0
    assert synth.num_qubits == n
    assert dt_synth < 0.25, f"synthesize_phase_polynomial(16, 120) too slow: {dt_synth:.3f}s"

    # 2. 16-qubit 400-gate full_reduce circuit optimization
    ops: list[Operation] = []
    for _ in range(400):
        r = rng.random()
        if r < 0.45:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(Operation("cx", (int(c), int(t))))
        elif r < 0.65:
            q = int(rng.integers(0, n))
            ops.append(Operation("h", (q,)))
        else:
            q = int(rng.integers(0, n))
            ops.append(Operation("rz", (q,), (float(rng.choice([math.pi / 4, -math.pi / 4, 0.5])),)))
    circ = Circuit(n, operations=tuple(ops))
    t0 = time.perf_counter()
    res = optimize_zx(circ, strategy="full_reduce")
    dt_opt = time.perf_counter() - t0
    assert res.circuit.num_qubits == n
    assert dt_opt < 0.25, f"optimize_zx(16, 400) too slow: {dt_opt:.3f}s"

    # 3. 64x64 GF(2) inversion & linear synthesis
    mat64 = _random_gln(64, rng)
    t0 = time.perf_counter()
    inv64 = _invert_f2(mat64)
    cnots64 = _pmh_synthesize_linear(mat64)
    dt_gf2 = time.perf_counter() - t0
    assert inv64.shape == (64, 64)
    assert len(cnots64) > 0
    assert dt_gf2 < 0.1, f"64x64 GF(2) ops too slow: {dt_gf2:.3f}s"
