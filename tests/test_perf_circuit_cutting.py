"""Correctness, equivalence, and performance tests for circuit cutting and QPD knitting."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.circuit_cutting import (
    CircuitCutResult,
    CircuitCutter,
    CutPlan,
    SubcircuitSpec,
    _auto_bisect_qubits_for_gate_cut,
    _GateCutTerm,
)
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Parameter
from openqml.sim import dense


def _make_wire_cut_circuit(
    n_qubits: int, num_cuts: int, seed: int = 42
) -> tuple[Circuit, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Build an n-qubit circuit with a 2-partition split having exactly num_cuts wire cuts."""
    rng = np.random.default_rng(seed)
    half = n_qubits // 2
    p0_qubits = list(range(half))
    p1_qubits = list(range(half - num_cuts, n_qubits))

    p0_ops: list[Operation] = []
    for q in p0_qubits:
        p0_ops.append(Operation("ry", (q,), params=(float(rng.uniform(0.2, 2.5)),)))
    for q in range(half - 1):
        p0_ops.append(Operation("cx", (q, q + 1)))
    for q in p0_qubits:
        p0_ops.append(Operation("rz", (q,), params=(float(rng.uniform(0.2, 2.5)),)))

    p1_ops: list[Operation] = []
    for q in p1_qubits:
        p1_ops.append(Operation("ry", (q,), params=(float(rng.uniform(0.2, 2.5)),)))
    for i in range(len(p1_qubits) - 1):
        p1_ops.append(Operation("cx", (p1_qubits[i], p1_qubits[i + 1])))
    for q in p1_qubits:
        p1_ops.append(Operation("rx", (q,), params=(float(rng.uniform(0.2, 2.5)),)))

    n0, n1 = len(p0_ops), len(p1_ops)
    return Circuit(n_qubits, p0_ops + p1_ops), (tuple(range(n0)), tuple(range(n0, n0 + n1)))


def _make_gate_cut_circuit(
    n_qubits: int, num_cuts: int, seed: int = 42, gate_types: tuple[str, ...] = ("cx", "cz", "rzz")
) -> tuple[Circuit, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Build an n-qubit circuit with exactly num_cuts cross-partition 2-qubit gates."""
    rng = np.random.default_rng(seed)
    half = n_qubits // 2
    ops: list[Operation] = []

    for q in range(n_qubits):
        ops.append(Operation("ry", (q,), params=(float(rng.uniform(0.2, 2.5)),)))
        ops.append(Operation("rz", (q,), params=(float(rng.uniform(0.2, 2.5)),)))
    for q in range(half - 1):
        ops.append(Operation("cx", (q, q + 1)))
    for q in range(half, n_qubits - 1):
        ops.append(Operation("cx", (q, q + 1)))

    for i in range(num_cuts):
        g = gate_types[i % len(gate_types)]
        ql = half - 1 - (i % half)
        qr = half + (i % (n_qubits - half))
        if g == "rzz":
            ops.append(Operation("rzz", (ql, qr), params=(float(rng.uniform(0.2, 1.5)),)))
        else:
            ops.append(Operation(g, (ql, qr)))
        for q in (ql, qr):
            ops.append(Operation("rx", (q,), params=(float(rng.uniform(0.2, 2.5)),)))

    for q in range(half - 1):
        ops.append(Operation("cx", (q, q + 1)))
    for q in range(half, n_qubits - 1):
        ops.append(Operation("cx", (q, q + 1)))
    for q in range(n_qubits):
        ops.append(Operation("ry", (q,), params=(float(rng.uniform(0.2, 2.5)),)))

    return Circuit(n_qubits, ops), (tuple(range(half)), tuple(range(half, n_qubits)))


def _make_hamiltonian(n_qubits: int) -> Hamiltonian:
    terms: list[PauliString] = []
    for q in range(n_qubits):
        chars = ["I"] * n_qubits
        chars[q] = "Z"
        terms.append(PauliString("".join(chars), 0.5))
    for q in range(n_qubits - 1):
        chars = ["I"] * n_qubits
        chars[q] = "X"
        chars[q + 1] = "X"
        terms.append(PauliString("".join(chars), 0.25))
    if n_qubits >= 4:
        chars = ["I"] * n_qubits
        chars[0] = "Y"
        chars[-1] = "Y"
        terms.append(PauliString("".join(chars), -0.35))
    return Hamiltonian(terms)


def test_circuit_cutting_strict_lazy_imports() -> None:
    """Importing openqml and circuit_cutting must never eagerly import heavy ML frameworks."""
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.interop; "
        "import openqml.interop.circuit_cutting; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported: {sorted(loaded)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n_qubits,num_cuts", [(6, 1), (8, 2), (10, 3), (12, 4)])
def test_wire_cut_exact_equivalence_single_and_hamiltonian(n_qubits: int, num_cuts: int) -> None:
    circ, parts = _make_wire_cut_circuit(n_qubits, num_cuts, seed=100 + n_qubits)
    cutter = CircuitCutter()
    plan = cutter.cut_wires(circ, partitions=parts)

    assert plan.method == "wire"
    assert plan.num_cuts == num_cuts
    assert len(plan.coeffs) == 8**num_cuts
    assert plan.gamma == pytest.approx(4.0**num_cuts)
    assert plan.gamma_squared == pytest.approx((4.0**num_cuts) ** 2)

    obs_single = PauliString("Z" * n_qubits)
    res_single = cutter.execute_and_reconstruct(plan, obs_single)
    exact_single = float(dense.expectation(circ, obs_single))
    assert isinstance(res_single, CircuitCutResult)
    assert res_single.num_terms == 8**num_cuts
    assert abs(res_single.expectation - exact_single) < 1e-10

    ham = _make_hamiltonian(n_qubits)
    res_ham = cutter.execute_and_reconstruct(plan, ham)
    exact_ham = float(dense.expectation(circ, ham))
    assert abs(res_ham.expectation - exact_ham) < 1e-10


@pytest.mark.parametrize("n_qubits,num_cuts", [(6, 1), (8, 2), (10, 3), (12, 4)])
def test_gate_cut_exact_equivalence_single_and_hamiltonian(n_qubits: int, num_cuts: int) -> None:
    circ, parts = _make_gate_cut_circuit(n_qubits, num_cuts, seed=200 + n_qubits)
    cutter = CircuitCutter()
    plan = cutter.cut_gates(circ, partitions=parts)

    assert plan.method == "gate"
    assert plan.num_cuts == num_cuts
    assert len(plan.coeffs) == 6**num_cuts
    assert plan.max_subcircuit_qubits == n_qubits // 2

    obs_single = PauliString("Z" * n_qubits)
    res_single = cutter.execute_and_reconstruct(plan, obs_single)
    exact_single = float(dense.expectation(circ, obs_single))
    assert res_single.num_terms == 6**num_cuts
    assert abs(res_single.expectation - exact_single) < 1e-10

    ham = _make_hamiltonian(n_qubits)
    res_ham = cutter.execute_and_reconstruct(plan, ham)
    exact_ham = float(dense.expectation(circ, ham))
    assert abs(res_ham.expectation - exact_ham) < 1e-10


@pytest.mark.parametrize("gate_name", ["cx", "cz", "rzz"])
def test_gate_cut_all_supported_two_qubit_gates_exact(gate_name: str) -> None:
    circ, parts = _make_gate_cut_circuit(6, 2, seed=77, gate_types=(gate_name,))
    cutter = CircuitCutter()
    plan = cutter.cut(circ, method="gate", partitions=parts)
    for word in ("ZZZZZZ", "XYZXYZ", "IYIXIZ", "XXXXXX"):
        res = cutter.execute_and_reconstruct(plan, word)
        exact = float(dense.expectation(circ, PauliString(word)))
        assert abs(res.expectation - exact) < 1e-10


def test_three_way_cyclic_wire_cut_and_idle_qubits_exact() -> None:
    """Verify multi-partition (P >= 3) cyclic wire cutting and idle-qubit handling."""
    rng = np.random.default_rng(19)
    # 7 qubits: qubit 6 is idle; partitions P0, P1, P2 form a cycle on qubits 0..5
    ops = [
        # P0: ops 0..3
        Operation("ry", (0,), params=(float(rng.uniform(0.3, 2.0)),)),
        Operation("ry", (1,), params=(float(rng.uniform(0.3, 2.0)),)),
        Operation("cx", (0, 1)),
        Operation("rz", (1,), params=(0.7,)),
        # P1: ops 4..7 (receives qubit 1 from P0, entangles with 2, 3)
        Operation("ry", (2,), params=(1.1,)),
        Operation("cx", (1, 2)),
        Operation("cx", (2, 3)),
        Operation("rx", (3,), params=(0.9,)),
        # P2: ops 8..11 (receives qubit 3 from P1, entangles with 4, 5)
        Operation("ry", (4,), params=(0.6,)),
        Operation("cx", (3, 4)),
        Operation("cx", (4, 5)),
        Operation("rz", (5,), params=(1.3,)),
        # Back to P0: ops 12..13 (receives qubit 5 from P2 -> cycle P0->P1->P2->P0)
        Operation("cx", (5, 0)),
        Operation("ry", (0,), params=(0.4,)),
    ]
    circ = Circuit(7, ops)
    partitions = ((0, 1, 2, 3, 12, 13), (4, 5, 6, 7), (8, 9, 10, 11))

    cutter = CircuitCutter()
    plan = cutter.cut_wires(circ, partitions=partitions)
    assert plan.num_cuts == 3

    # Test both Z (nonzero on idle q6) and X (zero on idle q6) observables
    obs_list = [
        PauliString("ZXYZXIZ"),
        PauliString("ZXYZXIX"),
        SparsePauliString(7, ((0, "X"), (3, "Y"), (5, "Z")), 1.5),
        SparseHamiltonian(
            (
                SparsePauliString(7, ((0, "Z"), (5, "Z")), 0.8),
                SparsePauliString(7, ((1, "X"), (4, "Y"), (6, "Z")), -0.4),
                SparsePauliString(7, ((2, "Z"), (6, "X")), 0.9),
            )
        ),
    ]
    for obs in obs_list:
        res = cutter.execute_and_reconstruct(plan, obs)
        exact = float(dense.expectation(circ, obs))
        assert abs(res.expectation - exact) < 1e-10


def test_three_way_gate_cut_exact() -> None:
    """Verify 3-partition gate cutting with einsum tensor contraction."""
    rng = np.random.default_rng(31)
    ops = [Operation("ry", (q,), params=(float(rng.uniform(0.2, 2.0)),)) for q in range(6)] + [
        Operation("cx", (0, 1)),
        Operation("cx", (2, 3)),
        Operation("cx", (4, 5)),
        Operation("cz", (1, 2)),
        Operation("cx", (3, 4)),
        Operation("rzz", (5, 0), params=(0.85,)),
        Operation("rx", (0,), params=(0.4,)),
        Operation("ry", (2,), params=(1.2,)),
        Operation("rz", (4,), params=(0.9,)),
    ]
    circ = Circuit(6, ops)
    partitions = ((0, 1), (2, 3), (4, 5))

    cutter = CircuitCutter()
    plan = cutter.cut_gates(circ, partitions=partitions)
    assert plan.num_cuts == 3
    assert plan.max_subcircuit_qubits == 2

    ham = _make_hamiltonian(6)
    res = cutter.execute_and_reconstruct(plan, ham)
    exact = float(dense.expectation(circ, ham))
    assert abs(res.expectation - exact) < 1e-10


def test_symbolic_parameter_bindings_wire_and_gate() -> None:
    theta = Parameter("theta")
    phi = Parameter("phi")
    ops = [
        Operation("ry", (0,), params=(theta,)),
        Operation("cx", (0, 1)),
        Operation("rz", (1,), params=(phi,)),
        Operation("cx", (1, 2)),
        Operation("rx", (2,), params=(theta + phi,)),
        Operation("cx", (2, 3)),
        Operation("ry", (3,), params=(0.5,)),
    ]
    circ = Circuit(4, ops)
    bindings = {"theta": 0.73, "phi": 1.29}
    obs = Hamiltonian([PauliString("ZZZZ", 0.6), PauliString("XYZX", -0.4)])
    exact = float(dense.expectation(circ, obs, bindings=bindings))

    cutter = CircuitCutter()

    w_plan = cutter.cut_wires(circ)
    w_res = cutter.execute_and_reconstruct(w_plan, obs, bindings=bindings)
    assert abs(w_res.expectation - exact) < 1e-10
    with pytest.raises(ValidationError):
        cutter.execute_and_reconstruct(w_plan, obs, bindings={"theta": 0.73})

    g_plan = cutter.cut_gates(circ, partitions=((0, 1), (2, 3)))
    g_res = cutter.execute_and_reconstruct(g_plan, obs, bindings=bindings)
    assert abs(g_res.expectation - exact) < 1e-10
    with pytest.raises(ValidationError):
        cutter.execute_and_reconstruct(g_plan, obs, bindings={"theta": 0.73})


def test_auto_bisect_wire_and_gate_including_kernighan_lin() -> None:
    cutter = CircuitCutter()

    # Auto wire bisection on 8-qubit circuit
    circ_w, _ = _make_wire_cut_circuit(8, 1, seed=55)
    plan_w = cutter.cut_wires(circ_w)
    assert plan_w.max_subcircuit_qubits < 8
    assert plan_w.num_cuts <= 2
    obs8 = PauliString("ZZZZZZZZ")
    res_w = cutter.execute_and_reconstruct(plan_w, obs8)
    assert abs(res_w.expectation - float(dense.expectation(circ_w, obs8))) < 1e-10

    # Auto gate bisection on 10-qubit circuit (exact bitmask path, n <= 14)
    circ_g, _ = _make_gate_cut_circuit(10, 2, seed=55)
    plan_g = cutter.cut_gates(circ_g)
    assert plan_g.max_subcircuit_qubits == 5
    assert plan_g.num_cuts == 2
    obs10 = PauliString("Z" * 10)
    res_g = cutter.execute_and_reconstruct(plan_g, obs10)
    assert abs(res_g.expectation - float(dense.expectation(circ_g, obs10))) < 1e-10

    # Auto gate bisection on 16-qubit circuit (Kernighan-Lin path, n > 14)
    # Two 8-qubit cliques connected by only 1 cross-edge (7, 8)
    ops16: list[Operation] = []
    for base in (0, 8):
        for i in range(base, base + 8):
            for j in range(i + 1, base + 8):
                ops16.append(Operation("cx", (i, j)))
    ops16.append(Operation("cz", (7, 8)))
    circ16 = Circuit(16, ops16)
    p0, p1 = _auto_bisect_qubits_for_gate_cut(circ16)
    assert len(p0) == 8 and len(p1) == 8
    assert {p0, p1} == {tuple(range(8)), tuple(range(8, 16))}


def test_manual_gate_terms_fallback_and_qasm_export() -> None:
    """Verify backward-compatible _gate_terms fallback path and OpenQASM export."""
    circ = Circuit(
        2,
        [
            Operation("ry", (0,), params=(0.8,)),
            Operation("ry", (1,), params=(1.1,)),
            Operation("cz", (0, 1)),
        ],
    )
    cutter = CircuitCutter()
    plan = cutter.cut_gates(circ, partitions=((0,), (1,)))
    qasm2 = cutter.export_subcircuits_qasm(plan, version=2)
    qasm3 = cutter.export_subcircuits_qasm(plan, version=3)
    assert len(qasm2) == 2 and len(qasm3) == 2
    assert all("OPENQASM" in s for s in qasm2)
    assert all("OPENQASM" in s for s in qasm3)

    # Construct a manual CutPlan with _gate_plan=None and _gate_terms populated
    s0 = SubcircuitSpec(
        subcircuit_id=0,
        circuit=Circuit(1, [Operation("ry", (0,), params=(0.8,))]),
        qubit_map={0: 0},
        final_qubits={0: 0},
        local_to_global={0: 0},
    )
    s1 = SubcircuitSpec(
        subcircuit_id=1,
        circuit=Circuit(1, [Operation("ry", (0,), params=(1.1,))]),
        qubit_map={1: 0},
        final_qubits={1: 0},
        local_to_global={0: 1},
    )
    manual_plan = CutPlan(
        method="gate",
        original_circuit=Circuit(
            2, [Operation("ry", (0,), params=(0.8,)), Operation("ry", (1,), params=(1.1,))]
        ),
        subcircuits=(s0, s1),
        partitions=((0,), (1,)),
        coeffs=(1.0,),
        _gate_terms=(_GateCutTerm(term_id=0, coeff=1.0, subcircuits=(s0, s1)),),
        _gate_plan=None,
    )
    res = cutter.execute_and_reconstruct(manual_plan, PauliString("ZZ"))
    exact = float(dense.expectation(manual_plan.original_circuit, PauliString("ZZ")))
    assert abs(res.expectation - exact) < 1e-12


def test_perf_multi_cut_latency_budget() -> None:
    """Ensure 3-cut and 4-cut wire/gate reconstructions run well under sub-second budgets."""
    cutter = CircuitCutter()

    # 10q 3-cut wire + 20-term Hamiltonian should complete in < 0.25s (was ~5.8s)
    circ_w3, parts_w3 = _make_wire_cut_circuit(10, 3, seed=9)
    ham10 = _make_hamiltonian(10)
    plan_w3 = cutter.cut_wires(circ_w3, partitions=parts_w3)
    t0 = time.perf_counter()
    res_w3 = cutter.execute_and_reconstruct(plan_w3, ham10)
    dt_w3 = time.perf_counter() - t0
    assert dt_w3 < 0.25, f"10q 3-cut wire Hamiltonian took {dt_w3:.3f}s"
    assert abs(res_w3.expectation - float(dense.expectation(circ_w3, ham10))) < 1e-10

    # 12q 4-cut gate cut + 24-term Hamiltonian should complete in < 0.5s (was > 30s)
    circ_g4, parts_g4 = _make_gate_cut_circuit(12, 4, seed=9)
    ham12 = _make_hamiltonian(12)
    t1 = time.perf_counter()
    plan_g4 = cutter.cut_gates(circ_g4, partitions=parts_g4)
    res_g4 = cutter.execute_and_reconstruct(plan_g4, ham12)
    dt_g4 = time.perf_counter() - t1
    assert dt_g4 < 0.5, f"12q 4-cut gate Hamiltonian took {dt_g4:.3f}s"
    assert abs(res_g4.expectation - float(dense.expectation(circ_g4, ham12))) < 1e-10


def test_bridge_mixed_gate_cutting_batches_and_general_schmidt():
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    rng = np.random.default_rng(72)
    raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    matrix = np.linalg.qr(raw)[0]
    theta = Parameter("theta")
    circuit = Circuit(3).h(0).rx(theta, 1).ry(0.3, 2).unitary(matrix, 2, 0, 1).rzz(theta, 0, 1)
    observables = [
        PauliString("XYZ"),
        SparsePauliString(3, ((1, "Z"), (2, "X"))),
        PauliString("ZYI") + 0.3 * PauliString("IYX"),
    ]
    bridge = UniversalHybridBridge(circuit, observables)
    values = np.array([[0.1], [0.7], [-1.2]])
    result = bridge.cut_and_evaluate(values, partition_a=(0, 2), max_memory_mb=16)
    assert result["reconstructed_value"].shape == (3, 3)
    np.testing.assert_allclose(result["reconstructed_value"], result["exact_value"], atol=3e-12)
    assert result["num_cuts"] == 2
    assert result["sampling_overhead_gamma"] == (None, None, None)
    assert result["num_subcircuit_pairs"] == sum(result["subcircuit_pairs_per_point"])
    assert result["subcircuit_pairs_per_point"] == (96, 96, 96)
    from openqml.errors import ResourceError

    with pytest.raises(ResourceError, match="max_subcircuit_pairs"):
        bridge.cut_and_evaluate(
            values,
            partition_a=(0, 2),
            max_subcircuit_pairs=result["num_subcircuit_pairs"] - 1,
            verify=False,
        )
    scalar = bridge.cut_and_evaluate(values[0], partition_a=(1,), verify=False)
    assert scalar["exact_value"] is None
    assert scalar["reconstructed_value"].shape == (3,)
    np.testing.assert_allclose(scalar["reconstructed_value"], result["exact_value"][0], atol=3e-12)


def test_bridge_physical_rzz_qpd_and_reverse_cx_orientation():
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    t = Parameter("t")
    circuit = Circuit(2).h(1).ry(0.42, 0).cx(1, 0).rzz(t, 1, 0).rx(0.71, 0)
    bridge = UniversalHybridBridge(circuit, PauliString("YX") + 0.7 * PauliString("ZZ"))
    angles = np.array([[-0.7], [0.0], [0.3]])
    result = bridge.cut_and_evaluate(angles, partition_a=(0,))
    np.testing.assert_allclose(result["reconstructed_value"], result["exact_value"], atol=2e-12)
    np.testing.assert_allclose(
        result["sampling_overhead_gamma"], 3 * (1 + 2 * abs(np.sin(angles[:, 0])))
    )
    assert result["num_subcircuit_pairs"] == 3 * 36
