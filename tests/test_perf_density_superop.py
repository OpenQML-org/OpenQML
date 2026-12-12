"""Tests and benchmarks for unified superoperator fusion in density-matrix simulation."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import openqml as oq
from openqml.ir.core import CHANNEL_GATES, UNITARY_GATES, Operation
from openqml.sim.dense import _TensorOps, _apply_matrix, _gate_matrix
from openqml.sim.density import (
    _density_pauli_expectation,
    _expectations_from_density,
    channel_kraus,
    density_matrix,
    diagonal_expectation,
)


def _naive_unfused_density(circuit, bindings=None):
    """Reference unfused evolution applying U rho U^dag and sum_k K_k rho K_k^dag."""
    ops = _TensorOps("numpy")
    n = circuit.num_qubits
    dim = 1 << n
    rho = np.zeros(dim * dim, dtype=np.complex128)
    rho[0] = 1.0
    bindings = {} if bindings is None else bindings

    def conj(state, mat, qubits):
        left = _apply_matrix(state, mat, qubits, 2 * n, ops)
        return _apply_matrix(left, mat.conj(), tuple(q + n for q in qubits), 2 * n, ops)

    for op in circuit.operations:
        if op.name == "barrier":
            continue
        if op.name in UNITARY_GATES:
            mat = _gate_matrix(op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix)
            rho = conj(rho, mat, op.qubits)
        elif op.name in CHANNEL_GATES | {"reset"}:
            kraus = channel_kraus(op, bindings)
            acc = np.zeros_like(rho)
            for k in kraus:
                acc = acc + conj(rho, np.asarray(k, dtype=np.complex128), op.qubits)
            rho = acc
        elif op.name == "measure":
            # Non-selective projective measurement for discarded classical bit
            p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
            p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
            rho = conj(rho, p0, op.qubits) + conj(rho, p1, op.qubits)
        else:
            raise ValueError(f"Unsupported op in naive reference: {op.name}")
    return rho.reshape(dim, dim)


def _make_noisy_circuit(n, depth=4, p_dep=0.01, p_amp=0.005, seed=42):
    c = oq.Circuit(n)
    rng = np.random.default_rng(seed)
    for d in range(depth):
        for q in range(n):
            c = c.ry(float(rng.uniform(0, 2 * np.pi)), q)
            c = c.rz(float(rng.uniform(0, 2 * np.pi)), q)
            c = c.depolarizing(p_dep, q)
            c = c.amplitude_damping(p_amp, q)
        for q in range(d % 2, n - 1, 2):
            c = c.cx(q, q + 1)
            c = c.depolarizing(p_dep, q)
            c = c.depolarizing(p_dep, q + 1)
    return c


def _assert_physical_density(rho, atol=1e-12):
    assert np.isclose(np.trace(rho), 1.0 + 0.0j, atol=atol)
    assert np.max(np.abs(rho - rho.conj().T)) < atol
    eigvals = np.linalg.eigvalsh(rho)
    assert float(np.min(eigvals)) >= -atol


def _pauli_matrix(word):
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    out = np.array([[1.0]], dtype=np.complex128)
    for ch in word:
        out = np.kron(out, mats[ch])
    return out


def _depolarizing_2q_kraus(p):
    p1 = (
        np.eye(2, dtype=np.complex128),
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    )
    ops = [math.sqrt(1.0 - p) * np.eye(4, dtype=np.complex128)]
    scale = math.sqrt(p / 15.0)
    for a in range(4):
        for b in range(4):
            if a == 0 and b == 0:
                continue
            ops.append(scale * np.kron(p1[a], p1[b]))
    return tuple(ops)


def _general_custom_1q_kraus(gamma=0.2, p_exc=0.35):
    """Generalized amplitude damping + slight coherent tilt (4 Kraus operators)."""
    k0 = math.sqrt(1.0 - p_exc) * np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], complex)
    k1 = math.sqrt(1.0 - p_exc) * np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], complex)
    k2 = math.sqrt(p_exc) * np.array([[math.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], complex)
    k3 = math.sqrt(p_exc) * np.array([[0.0, 0.0], [math.sqrt(gamma), 0.0]], complex)
    return (k0, k1, k2, k3)


def _general_custom_2q_kraus():
    """Valid 3-operator non-depolarizing 2-qubit CPTP Kraus channel."""
    p = 0.15
    q = 0.10
    ix = np.kron(np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))
    zi = np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.eye(2, dtype=complex))
    k0 = math.sqrt(1.0 - p - q) * np.eye(4, dtype=complex)
    k1 = math.sqrt(p) * ix
    k2 = math.sqrt(q) * zi
    return (k0, k1, k2)


@pytest.mark.parametrize("n_qubits", [4, 6, 8])
def test_superop_fusion_parity_and_physicality(n_qubits):
    """Verify <1e-12 parity against unfused reference and CPTP invariants on 4q-8q circuits."""
    c = _make_noisy_circuit(n_qubits, depth=3 if n_qubits < 8 else 2, seed=100 + n_qubits)
    # Add phase_damping, bit_flip, phase_flip, non-adjacent CX/CZ/SWAP, and reset
    c = c.phase_damping(0.07, 0)
    c = c.bit_flip(0.05, 1)
    c = c.phase_flip(0.04, 2)
    c = c.cz(0, n_qubits - 1)
    c = c.swap(1, n_qubits - 2)
    c = c.cx(n_qubits - 1, 0)
    c = c.h(0).rx(0.41, 0).depolarizing(0.03, 0).amplitude_damping(0.06, 0)
    c = c.reset(n_qubits - 1).ry(0.73, n_qubits - 1)

    rho_fused = density_matrix(c, backend="numpy", max_memory_mb=512)
    rho_ref = _naive_unfused_density(c)

    max_err = float(np.max(np.abs(rho_fused - rho_ref)))
    assert max_err < 1e-12, f"Parity mismatch on {n_qubits}q: max_err={max_err:.3e}"
    _assert_physical_density(rho_fused)


def test_custom_1q_and_2q_kraus_and_non_adjacent_2q_unitaries():
    """Verify custom 1q/2q Kraus, 2q depolarizing, and general non-adjacent 2q unitaries."""
    n = 5
    rng = np.random.default_rng(7)
    # Random 2-qubit unitary via QR decomposition
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u2, _ = np.linalg.qr(a)

    c = oq.Circuit(n)
    for q in range(n):
        c = c.h(q).rz(0.2 * (q + 1), q)
    # Custom 1q Kraus fused with 1q gates before and after
    c = c.append(Operation("kraus", (1,), kraus=_general_custom_1q_kraus(0.25, 0.4)))
    c = c.ry(0.55, 1).depolarizing(0.08, 1)
    # General non-adjacent 2q unitary (both orders q0 < q1 and q0 > q1)
    c = c.append(Operation("unitary", (0, 3), matrix=u2))
    c = c.append(Operation("unitary", (4, 1), matrix=u2))
    # 2q depolarizing Kraus channel (both orders)
    c = c.append(Operation("kraus", (0, 4), kraus=_depolarizing_2q_kraus(0.12)))
    c = c.append(Operation("kraus", (3, 1), kraus=_depolarizing_2q_kraus(0.09)))
    # General custom 3-operator 2q Kraus channel (swapped wire order)
    c = c.append(Operation("kraus", (4, 2), kraus=_general_custom_2q_kraus()))
    # Discarded measurement (dephasing) fused with surrounding 1q gates
    c = oq.Circuit(n, operations=c.operations, num_clbits=1)
    c = c.ry(0.3, 2).measure(2, 0).rx(0.4, 2).phase_damping(0.1, 2)

    rho_fused = density_matrix(c, backend="numpy")
    rho_ref = _naive_unfused_density(c)

    max_err = float(np.max(np.abs(rho_fused - rho_ref)))
    assert max_err < 1e-12, f"Custom Kraus / 2q unitary mismatch: max_err={max_err:.3e}"
    _assert_physical_density(rho_fused)


def test_fast_diagonal_and_pauli_expectations():
    """Verify O(2^n) diagonal/Pauli-Z and general Pauli expectations to <1e-12."""
    n = 6
    c = _make_noisy_circuit(n, depth=3, seed=99)
    rho = density_matrix(c, backend="numpy")
    ops = _TensorOps("numpy")

    pauli_words = [
        "IIIIII",
        "ZIIIII",
        "IIZIII",
        "ZZZZZZ",
        "ZIZIZI",
        "XIIIII",
        "IYIIII",
        "XYZIZI",
        "XXYYZZ",
    ]
    for word in pauli_words:
        got = float(_density_pauli_expectation(rho, word, n, ops))
        ref = float(np.real(np.trace(_pauli_matrix(word) @ rho)))
        assert abs(got - ref) < 1e-12, f"Pauli {word}: got={got}, ref={ref}"

    # Verify _expectations_from_density with mixed diagonal & off-diagonal observables
    obs = [oq.PauliString(w) for w in pauli_words]
    got_vec = _expectations_from_density(rho, obs, n, ops)
    for idx, word in enumerate(pauli_words):
        ref = float(np.real(np.trace(_pauli_matrix(word) @ rho)))
        assert abs(float(got_vec[idx]) - ref) < 1e-12

    # Verify arbitrary diagonal observable via diagonal_expectation in O(2^n)
    rng = np.random.default_rng(123)
    diag_obs = rng.standard_normal(1 << n)
    got_diag = diagonal_expectation(rho, diag_obs)
    ref_diag = float(np.real(np.trace(np.diag(diag_obs) @ rho)))
    assert abs(got_diag - ref_diag) < 1e-12


def test_batched_parameters_parity():
    """Verify batched parameter bindings maintain <1e-12 parity with scalar runs."""
    theta = oq.Parameter("theta")
    p = oq.Parameter("p")
    c = (
        oq.Circuit(4)
        .ry(theta, 0)
        .depolarizing(p, 0)
        .cx(0, 1)
        .amplitude_damping(p, 1)
        .rz(theta, 2)
        .cx(1, 3)
    )
    thetas = np.array([0.2, 0.9, 1.7])
    ps = np.array([0.01, 0.05, 0.12])
    batched = density_matrix(c, {"theta": thetas, "p": ps}, backend="numpy")
    assert batched.shape == (3, 16, 16)
    for i in range(3):
        scalar = density_matrix(c, {"theta": float(thetas[i]), "p": float(ps[i])}, backend="numpy")
        assert float(np.max(np.abs(batched[i] - scalar))) < 1e-12
        _assert_physical_density(batched[i])


def test_benchmark_8q_and_10q_noisy_speedup():
    """Real wall-clock before/after benchmark on 8q and 10q noisy circuits."""
    # 8q noisy circuit: full unfused reference vs fused density_matrix
    c8 = _make_noisy_circuit(8, depth=4, seed=42)
    rho8_fused = density_matrix(c8, backend="numpy", max_memory_mb=512)
    rho8_ref = _naive_unfused_density(c8)
    assert float(np.max(np.abs(rho8_fused - rho8_ref))) < 1e-12

    t0 = time.perf_counter()
    _naive_unfused_density(c8)
    t8_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(3):
        density_matrix(c8, backend="numpy", max_memory_mb=512)
    t8_after = (time.perf_counter() - t0) / 3.0
    speedup_8 = t8_before / t8_after
    print(f"\n[8q noisy benchmark] before={t8_before*1000:.2f} ms, after={t8_after*1000:.2f} ms, speedup={speedup_8:.2f}x")
    assert speedup_8 > 3.0, f"Expected >3x speedup on 8q, got {speedup_8:.2f}x"

    # 10q noisy circuit (depth=2 for fast pytest runtime): unfused vs fused
    c10 = _make_noisy_circuit(10, depth=2, seed=42)
    t0 = time.perf_counter()
    rho10_ref = _naive_unfused_density(c10)
    t10_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    rho10_fused = density_matrix(c10, backend="numpy", max_memory_mb=512)
    t10_after = time.perf_counter() - t0

    assert float(np.max(np.abs(rho10_fused - rho10_ref))) < 1e-12
    _assert_physical_density(rho10_fused)
    speedup_10 = t10_before / t10_after
    print(f"[10q noisy benchmark] before={t10_before*1000:.2f} ms, after={t10_after*1000:.2f} ms, speedup={speedup_10:.2f}x")
    assert speedup_10 > 3.0, f"Expected >3x speedup on 10q, got {speedup_10:.2f}x"
