"""Correctness parity and wall-clock performance tests for statevector gate fusion."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.sim._fusion import FixedMatrix, fuse_circuit_gates
from openqml.sim.dense import _apply_numpy, _numpy_pauli_expectation


def _make_layered_circuit(num_qubits: int, layers: int = 8, seed: int = 42) -> oq.Circuit:
    c = oq.Circuit(num_qubits)
    rng = np.random.default_rng(seed)
    for _ in range(layers):
        for q in range(num_qubits):
            c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
        for q in range(num_qubits - 1):
            c = c.cx(q, q + 1)
    return c


def _make_mixed_random_circuit(num_qubits: int, seed: int = 123) -> oq.Circuit:
    """Build a circuit exercising 1q, 2q (adjacent & non-adjacent), 3q, controlled, and diagonal gates."""
    c = oq.Circuit(num_qubits)
    rng = np.random.default_rng(seed)
    for q in range(num_qubits):
        c = c.h(q)
        c = c.rx(float(rng.uniform(-np.pi, np.pi)), q)
        c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
        c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
    # Adjacent and reversed-direction 2q gates
    for q in range(0, num_qubits - 1, 2):
        c = c.cx(q, q + 1)
        c = c.rzz(float(rng.uniform(-np.pi, np.pi)), q + 1, q)
    # Non-adjacent 2q gates
    for q in range(num_qubits - 2):
        c = c.cz(q, q + 2)
        c = c.cp(float(rng.uniform(-np.pi, np.pi)), q + 2, q)
        c = c.crx(float(rng.uniform(-np.pi, np.pi)), q, q + 2)
    # Diagonal run
    for q in range(num_qubits):
        c = c.s(q)
        c = c.t(q)
        c = c.p(float(rng.uniform(-np.pi, np.pi)), q)
    # 3q gates (CCX, CSWAP)
    if num_qubits >= 3:
        c = c.ccx(0, 1, 2)
        c = c.ccx(num_qubits - 1, 0, num_qubits // 2)
        c = c.cswap(0, num_qubits - 1, 1)
    # Trailing rotations on right-most wires (exercises R=1, R=2, R=4 BLAS paths)
    for q in range(max(0, num_qubits - 4), num_qubits):
        c = c.u(
            float(rng.uniform(-np.pi, np.pi)),
            float(rng.uniform(-np.pi, np.pi)),
            float(rng.uniform(-np.pi, np.pi)),
            q,
        )
    if num_qubits >= 4:
        c = c.cx(num_qubits - 2, num_qubits - 1)
        c = c.cx(num_qubits - 3, num_qubits - 2)
        c = c.cx(num_qubits - 4, num_qubits - 3)
        c = c.ry(float(rng.uniform(-np.pi, np.pi)), num_qubits - 1)
    return c


@pytest.mark.parametrize("num_qubits", [4, 8, 12, 14, 16])
def test_fused_vs_unfused_statevector_parity(num_qubits: int) -> None:
    c = _make_mixed_random_circuit(num_qubits, seed=100 + num_qubits)
    sv_fused = oq.statevector(c, backend="numpy", fusion=True)
    sv_unfused = oq.statevector(c, backend="numpy", fusion=False)
    err = float(np.max(np.abs(sv_fused - sv_unfused)))
    assert err < 1e-12, f"num_qubits={num_qubits}: max abs diff {err:.3e} >= 1e-12"
    assert abs(float(np.vdot(sv_fused, sv_fused).real) - 1.0) < 1e-12


def test_fused_vs_unfused_parametric_scalar_and_batched() -> None:
    num_qubits = 12
    c = oq.Circuit(num_qubits)
    a, b, g = oq.Parameter("a"), oq.Parameter("b"), oq.Parameter("g")
    for q in range(num_qubits):
        c = c.ry(a + 0.1 * q, q)
        c = c.rz(b - 0.05 * q, q)
    for q in range(num_qubits - 1):
        c = c.cx(q, q + 1)
    for q in range(0, num_qubits - 1, 2):
        c = c.rzz(g, q, q + 1)
    for q in range(num_qubits):
        c = c.rx(a - b, q)

    # Scalar bindings
    scalar_bindings = {"a": 0.73, "b": -1.12, "g": 0.45}
    sv_fused = oq.statevector(c, scalar_bindings, backend="numpy", fusion=True)
    sv_unfused = oq.statevector(c, scalar_bindings, backend="numpy", fusion=False)
    assert float(np.max(np.abs(sv_fused - sv_unfused))) < 1e-12

    # Batched bindings
    batch_bindings = {
        "a": np.array([0.1, 0.5, -0.9]),
        "b": np.array([-0.3, 0.8, 1.2]),
        "g": np.array([0.2, -0.4, 0.6]),
    }
    sv_fused_b = oq.statevector(c, batch_bindings, backend="numpy", fusion=True)
    sv_unfused_b = oq.statevector(c, batch_bindings, backend="numpy", fusion=False)
    assert sv_fused_b.shape == (3, 1 << num_qubits)
    assert float(np.max(np.abs(sv_fused_b - sv_unfused_b))) < 1e-12


def test_pure_diagonal_circuit_fused_vs_unfused() -> None:
    num_qubits = 12
    c = oq.Circuit(num_qubits)
    for q in range(num_qubits):
        c = c.h(q)
    rng = np.random.default_rng(7)
    for q in range(num_qubits):
        c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
    for q in range(num_qubits - 1):
        c = c.cz(q, q + 1)
        c = c.rzz(float(rng.uniform(-np.pi, np.pi)), q, q + 1)
    for q in range(0, num_qubits - 2):
        c = c.cp(float(rng.uniform(-np.pi, np.pi)), q, q + 2)
    sv_fused = oq.statevector(c, backend="numpy", fusion=True)
    sv_unfused = oq.statevector(c, backend="numpy", fusion=False)
    assert float(np.max(np.abs(sv_fused - sv_unfused))) < 1e-12


def test_apply_numpy_non_contiguous_and_unsorted_3q_4q() -> None:
    num_qubits = 12
    rng = np.random.default_rng(99)
    state = rng.standard_normal(1 << num_qubits) + 1j * rng.standard_normal(1 << num_qubits)
    state /= np.linalg.norm(state)

    for qubits in [(0, 1, 2), (9, 10, 11), (8, 9, 10), (1, 5, 10), (10, 2, 6), (0, 1, 2, 3), (8, 9, 10, 11), (7, 8, 9, 10), (0, 3, 7, 11), (11, 4, 8, 1)]:
        dim = 1 << len(qubits)
        a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        q_mat, _ = np.linalg.qr(a)
        got = _apply_numpy(state, q_mat, qubits, num_qubits)

        # Reference via full tensor transpose
        local = tuple(qubits) + tuple(w for w in range(num_qubits) if w not in qubits)
        inv = [0] * num_qubits
        for i, w in enumerate(local):
            inv[w] = i
        blk = state.reshape((2,) * num_qubits).transpose(local).reshape(dim, -1)
        ref = (q_mat @ blk).reshape((2,) * num_qubits).transpose(inv).reshape(-1)
        err = float(np.max(np.abs(got - ref)))
        assert err < 1e-12, f"qubits={qubits}: max abs diff {err:.3e}"


def test_pauli_expectations_parity_14q() -> None:
    num_qubits = 14
    c = _make_layered_circuit(num_qubits, layers=4, seed=11)
    sv_fused = oq.statevector(c, backend="numpy", fusion=True)
    sv_unfused = oq.statevector(c, backend="numpy", fusion=False)
    assert float(np.max(np.abs(sv_fused - sv_unfused))) < 1e-12

    paulis_list = [
        "I" * num_qubits,
        "Z" + "I" * (num_qubits - 1),
        "I" * (num_qubits - 1) + "Z",
        "I" * 6 + "Z" + "I" * 7,
        "Z" * num_qubits,
        "ZZ" + "I" * (num_qubits - 2),
        "X" + "I" * (num_qubits - 1),
        "Y" * 4 + "X" * 4 + "Z" * 6,
    ]
    for p in paulis_list:
        val_fused = float(oq.expectation(c, oq.PauliString(p), backend="numpy", fusion=True))
        val_unfused = float(oq.expectation(c, oq.PauliString(p), backend="numpy", fusion=False))
        val_direct = float(_numpy_pauli_expectation(sv_fused, p))
        assert abs(val_fused - val_unfused) < 1e-12, f"{p}: fused={val_fused} unfused={val_unfused}"
        assert abs(val_direct - val_unfused) < 1e-12, f"{p}: direct={val_direct} unfused={val_unfused}"


def test_fixed_matrix_bytes_backing_and_contiguity() -> None:
    arr = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    fm_from_tuple = FixedMatrix(((0 + 0j, 1 + 0j), (1 + 0j, 0 + 0j)))
    assert np.array_equal(fm_from_tuple.as_numpy(), arr)
    assert not fm_from_tuple.as_numpy().flags.writeable
    assert fm_from_tuple.values == ((0j, (1 + 0j)), ((1 + 0j), 0j))
    assert hash(fm_from_tuple) == hash(FixedMatrix(((0j, 1 + 0j), (1 + 0j, 0j))))

    c16 = _make_layered_circuit(16, layers=8, seed=42)
    blocks = fuse_circuit_gates(c16.operations, 16, max_qubits=4, fold_constants=True)
    assert len(blocks) <= 40
    contiguous = sum(
        1 for b in blocks if len(b.qubits) <= 1 or (b.qubits[-1] - b.qubits[0] + 1 == len(b.qubits))
    )
    assert contiguous >= len(blocks) - 2


def test_lazy_imports_preserved_on_cold_statevector() -> None:
    code = (
        "import sys, openqml as oq\n"
        "c = oq.Circuit(16)\n"
        "for q in range(16): c = c.ry(0.3, q)\n"
        "for q in range(15): c = c.cx(q, q + 1)\n"
        "_ = oq.statevector(c)\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'\n"
        "assert 'jax' not in sys.modules, 'jax eagerly imported!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


def test_benchmark_16q_18q_20q_speedup() -> None:
    for n in (16, 18, 20):
        c = _make_layered_circuit(n, layers=8, seed=42)
        # Warmup fused
        sv_fused = oq.statevector(c, backend="numpy", fusion=True)
        fused_runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            sv_fused = oq.statevector(c, backend="numpy", fusion=True)
            fused_runs.append((time.perf_counter() - t0) * 1000.0)
        fused_ms = float(np.median(fused_runs))

        # Single unfused reference run for 16q (sanity speedup + parity)
        if n == 16:
            t0 = time.perf_counter()
            sv_unfused = oq.statevector(c, backend="numpy", fusion=False)
            unfused_ms = (time.perf_counter() - t0) * 1000.0
            assert float(np.max(np.abs(sv_fused - sv_unfused))) < 1e-12
            assert fused_ms < unfused_ms, f"16q fused ({fused_ms:.2f} ms) not faster than unfused ({unfused_ms:.2f} ms)"
        assert abs(float(np.vdot(sv_fused, sv_fused).real) - 1.0) < 1e-12
