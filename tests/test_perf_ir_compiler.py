"""Correctness, equivalence, and performance tests for openqml.ir.compiler."""

from __future__ import annotations

import random
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml import (
    Circuit,
    ClassicalCondition,
    Parameter,
    circuit_stats,
    decompose,
    inverse,
    simplify,
    statevector,
)
from openqml.ir.compiler import QASM_BASIS, fuse_1q_gates, rename_parameters
from openqml.ir.core import CircuitBuilder


def _circuit_unitary(circuit: Circuit, bindings: dict[str, float] | None = None) -> np.ndarray:
    """Compute the full 2^n x 2^n unitary matrix (including global phase) via statevector."""
    n = circuit.num_qubits
    dim = 1 << n
    if bindings:
        active = set(circuit.parameters)
        filtered = {k: v for k, v in bindings.items() if k in active}
        bound = circuit.bind(filtered) if filtered else circuit
    else:
        bound = circuit
    mat = np.empty((dim, dim), dtype=np.complex128)
    for col in range(dim):
        prep = Circuit(n)
        for q in range(n):
            if (col >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        mat[:, col] = statevector(prep.compose(bound))
    return mat


def _assert_unitary_exact(
    left: Circuit,
    right: Circuit,
    bindings: dict[str, float] | None = None,
    *,
    atol: float = 1e-11,
) -> None:
    u_left = _circuit_unitary(left, bindings)
    u_right = _circuit_unitary(right, bindings)
    assert np.allclose(u_left, u_right, atol=atol), (
        f"Exact unitary mismatch (max abs diff = {np.max(np.abs(u_left - u_right)):.3e})"
    )


def _build_random_variational(
    n_qubits: int, n_gates: int, *, seed: int = 0, symbolic: bool = False
) -> Circuit:
    rng = random.Random(seed)
    builder = CircuitBuilder(n_qubits)
    params = [Parameter(f"t{i}") for i in range(min(12, max(4, n_qubits)))] if symbolic else None
    for idx in range(n_gates):
        r = rng.random()
        q = rng.randrange(n_qubits)
        if r < 0.24:
            ang = params[idx % len(params)] if symbolic else rng.uniform(-3.0, 3.0)
            builder.rz(ang, q)
        elif r < 0.48:
            ang = params[idx % len(params)] if symbolic else rng.uniform(-3.0, 3.0)
            builder.ry(ang, q)
        elif r < 0.64:
            ang = params[idx % len(params)] if symbolic else rng.uniform(-3.0, 3.0)
            builder.rx(ang, q)
        elif r < 0.78:
            q2 = (q + 1) % n_qubits
            builder.cx(q, q2)
        elif r < 0.88:
            q2 = (q + 1) % n_qubits
            ang = params[idx % len(params)] if symbolic else rng.uniform(-3.0, 3.0)
            builder.rzz(ang, q, q2)
        else:
            builder.h(q)
    return builder.build()


def _build_random_clifford_t(n_qubits: int, n_gates: int, *, seed: int = 0) -> Circuit:
    rng = random.Random(seed)
    builder = CircuitBuilder(n_qubits)
    gates_1q = ("h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg")
    for _ in range(n_gates):
        r = rng.random()
        q = rng.randrange(n_qubits)
        if r < 0.65:
            getattr(builder, rng.choice(gates_1q))(q)
        elif r < 0.85:
            builder.cx(q, (q + 1) % n_qubits)
        elif r < 0.95:
            builder.cz(q, (q + 1) % n_qubits)
        elif n_qubits >= 3:
            builder.ccx(q, (q + 1) % n_qubits, (q + 2) % n_qubits)
        else:
            builder.swap(0, 1)
    return builder.build()


def test_strict_lazy_imports_in_fresh_subprocess() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.ir\n"
        "import openqml.ir.compiler\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


def test_frontier_cancellation_and_commutation_exact_phase() -> None:
    theta = Parameter("theta")
    phi = Parameter("phi")

    # Disjoint-qubit cancellation and cascading frontier unmasking.
    c1 = Circuit(3).h(0).x(0).h(1).x(0).h(0).cx(0, 2).h(1).cx(0, 2)
    s1 = simplify(c1)
    assert s1.operations == ()
    _assert_unitary_exact(c1, s1)

    # Z-diagonal commutation past CX control and RZZ.
    c2 = Circuit(2).rz(theta, 0).cx(0, 1).rz(-theta, 0)
    s2 = simplify(c2)
    assert len(s2.operations) == 1 and s2.operations[0].name == "cx"
    _assert_unitary_exact(c2, s2, {"theta": 0.41})

    c3 = Circuit(2).t(0).cz(0, 1).tdg(0).rz(phi, 1).rzz(0.3, 1, 0).rz(-phi, 1)
    s3 = simplify(c3)
    assert len(s3.operations) == 2
    _assert_unitary_exact(c3, s3, {"phi": -0.73})

    # X-diagonal commutation past CX target.
    c4 = Circuit(2).rx(theta, 1).cx(0, 1).rx(-theta, 1)
    s4 = simplify(c4)
    assert len(s4.operations) == 1 and s4.operations[0].name == "cx"
    _assert_unitary_exact(c4, s4, {"theta": 1.17})

    # 2q gate cancellation across 1q commuting gates on both wires.
    c5 = Circuit(2).cx(0, 1).z(0).x(1).cx(0, 1)
    s5 = simplify(c5)
    assert [op.name for op in s5.operations] == ["z", "x"]
    _assert_unitary_exact(c5, s5)

    c6 = Circuit(2).cz(0, 1).rz(theta, 0).s(1).cz(1, 0)
    s6 = simplify(c6)
    assert [op.name for op in s6.operations] == ["rz", "s"]
    _assert_unitary_exact(c6, s6, {"theta": 0.55})

    # Symmetric 2q rotation fusion with reversed wire order.
    c7 = Circuit(2).rzz(theta, 0, 1).z(0).rzz(-theta, 1, 0)
    s7 = simplify(c7)
    assert [op.name for op in s7.operations] == ["z"]
    _assert_unitary_exact(c7, s7, {"theta": 0.89})

    # Exact global phase: 2*pi rotation is preserved (-I).
    c_phase = Circuit(1).rx(np.pi, 0).rx(np.pi, 0)
    s_phase = simplify(c_phase)
    assert len(s_phase.operations) == 1
    _assert_unitary_exact(c_phase, s_phase)

    # Barriers prevent cancellation across fences.
    c_bar = Circuit(2).x(0).barrier(0).x(0).z(1).barrier().z(1)
    s_bar = simplify(c_bar)
    assert s_bar is c_bar

    # Zero-overhead fixpoint: already simplified circuit returns identical object.
    assert simplify(s3) is s3


@pytest.mark.parametrize("seed", range(12))
def test_random_clifford_t_compiler_pipeline_exact_equivalence(seed: int) -> None:
    n_qubits = 3 + (seed % 2)
    c = _build_random_clifford_t(n_qubits, 36, seed=100 + seed)

    c_simp = simplify(c)
    assert len(c_simp.operations) <= len(c.operations)
    assert simplify(c_simp) is c_simp
    _assert_unitary_exact(c, c_simp)

    c_fused = fuse_1q_gates(c_simp)
    assert len(c_fused.operations) <= len(c_simp.operations)
    _assert_unitary_exact(c, c_fused)

    c_pry = decompose(c, basis={"p", "ry", "cx"})
    assert all(op.name in {"p", "ry", "cx"} for op in c_pry.operations)
    _assert_unitary_exact(c, c_pry)

    c_qasm = decompose(c, basis=QASM_BASIS)
    assert all(op.name in QASM_BASIS for op in c_qasm.operations)
    _assert_unitary_exact(c, c_qasm)

    c_inv = inverse(c)
    _assert_unitary_exact(c.compose(c_inv), Circuit(n_qubits))


@pytest.mark.parametrize("seed", range(12))
def test_random_variational_compiler_pipeline_exact_equivalence(seed: int) -> None:
    n_qubits = 3 + (seed % 2)
    c = _build_random_variational(n_qubits, 40, seed=200 + seed, symbolic=False)

    c_simp = simplify(c)
    assert len(c_simp.operations) <= len(c.operations)
    assert simplify(c_simp) is c_simp
    _assert_unitary_exact(c, c_simp)

    c_fused = fuse_1q_gates(c_simp)
    assert len(c_fused.operations) <= len(c_simp.operations)
    _assert_unitary_exact(c, c_fused)

    c_pry = decompose(c, basis={"p", "ry", "cx"})
    assert all(op.name in {"p", "ry", "cx"} for op in c_pry.operations)
    _assert_unitary_exact(c, c_pry)

    c_inv = inverse(c)
    _assert_unitary_exact(c.compose(c_inv), Circuit(n_qubits))


@pytest.mark.parametrize("seed", range(6))
def test_symbolic_and_nonlinear_circuits_exact_equivalence(seed: int) -> None:
    c = _build_random_variational(3, 30, seed=300 + seed, symbolic=True)
    t0 = Parameter("t0")
    c = c.ry(t0 * t0, 0).ry(t0 * t0, 0).with_global_phase(t0 / 2)

    c_simp = simplify(c)
    c_pry = decompose(c_simp, basis={"p", "ry", "cx"})
    c_inv = inverse(c_simp)
    c_ren = rename_parameters(c_simp, {"t0": "alpha"})
    assert "alpha" in c_ren.parameters and "t0" not in c_ren.parameters

    bindings = {p: 0.13 * (i + 1) - 0.5 for i, p in enumerate(c.parameters)}
    _assert_unitary_exact(c, c_simp, bindings)
    _assert_unitary_exact(c, c_pry, bindings)
    _assert_unitary_exact(c_simp.compose(c_inv), Circuit(3), bindings)


def test_control_flow_and_sparse_high_qubit_circuits() -> None:
    # Nested conditional blocks.
    branch_a = Circuit(2).x(0).h(1).x(0)
    branch_b = Circuit(2).rz(0.3, 0).cx(0, 1).rz(-0.3, 0)
    c = Circuit(2, num_clbits=1).measure(0, 0).if_else(ClassicalCondition((0,), 1), branch_a, branch_b)
    s = simplify(c)
    assert len(s.operations[1].blocks[0].operations) == 1
    assert len(s.operations[1].blocks[1].operations) == 1
    st = circuit_stats(s)
    assert st.conditionals == 1 and st.measurements == 1

    # Sparse register scaling (10^9 qubits) remains O(G).
    huge = Circuit(1_000_000_000).h(999_999_999).x(0).h(999_999_999)
    huge_s = simplify(huge)
    assert len(huge_s.operations) == 1 and huge_s.operations[0].name == "x"
    assert circuit_stats(huge_s).depth == 1
    huge_f = fuse_1q_gates(Circuit(1_000_000_000).h(42).t(42).h(42))
    assert len(huge_f.operations) == 1 and huge_f.operations[0].name == "u"


def test_large_scale_compiler_performance_and_gate_reduction() -> None:
    c_var = _build_random_variational(50, 5000, seed=3)
    c_ct = _build_random_clifford_t(50, 5000, seed=6)

    def median_ms(fn, runs: int = 5) -> tuple[float, object]:
        times = []
        res = None
        for _ in range(runs):
            t0 = time.perf_counter()
            res = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times), res

    t_s_var, s_var = median_ms(lambda: simplify(c_var))
    t_s_ct, s_ct = median_ms(lambda: simplify(c_ct))
    t_dp_var, dp_var = median_ms(lambda: decompose(c_var, basis={"p", "ry", "cx"}))
    t_dp_ct, dp_ct = median_ms(lambda: decompose(c_ct, basis={"p", "ry", "cx"}))
    t_inv_var, _ = median_ms(lambda: inverse(c_var))
    t_st_var, st_var = median_ms(lambda: circuit_stats(c_var))
    t_f1_var, f1_var = median_ms(lambda: fuse_1q_gates(c_var))

    # Gate reductions must be substantial on 50q/5000g circuits.
    assert len(s_var.operations) < 4200
    assert len(s_ct.operations) < 4400
    assert len(f1_var.operations) < 3000
    assert st_var.gates == 5000 and st_var.num_qubits == 50
    assert all(op.name in {"p", "ry", "cx"} for op in dp_var.operations)
    assert all(op.name in {"p", "ry", "cx"} for op in dp_ct.operations)

    # Generous upper bounds to stay flake-free across CI hardware while catching regressions.
    assert t_s_var < 500.0
    assert t_s_ct < 500.0
    assert t_dp_var < 500.0
    assert t_dp_ct < 500.0
    assert t_inv_var < 500.0
    assert t_st_var < 200.0
    assert t_f1_var < 500.0
