"""Parity, spectral properties, and wall-clock benchmarks for QNG Fubini-Study metric."""

from __future__ import annotations

import time

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.geometry import quantum_metric
from openqml.autodiff.qng import (
    CompiledFubiniStudyMetric,
    QuantumNaturalGradientOptimizer,
    fubini_study_metric,
    quantum_fisher_information,
)
from openqml.sim.dense import statevector


def _build_mixed_gate_circuit(n_qubits: int, n_layers: int) -> oq.Circuit:
    """Build a variational circuit using rx, ry, rz, rxx, rzz, cx, and cz gates."""
    c = oq.Circuit(n_qubits)
    idx = 0
    for layer in range(n_layers):
        for q in range(n_qubits):
            gate_kind = (layer + q) % 3
            p = oq.Parameter(f"t_{idx}")
            idx += 1
            if gate_kind == 0:
                c = c.rx(p, q)
            elif gate_kind == 1:
                c = c.ry(p, q)
            else:
                c = c.rz(p, q)
        for q in range(0, n_qubits - 1, 2):
            if layer % 2 == 0:
                c = c.rxx(oq.Parameter(f"t_{idx}"), q, q + 1)
            else:
                c = c.rzz(oq.Parameter(f"t_{idx}"), q, q + 1)
            idx += 1
        for q in range(n_qubits - 1):
            if (layer + q) % 2 == 0:
                c = c.cx(q, q + 1)
            else:
                c = c.cz(q, q + 1)
    return c


def _build_hea_circuit(n_qubits: int, n_layers: int) -> oq.Circuit:
    """Hardware-efficient ansatz with 2*n_qubits*n_layers parameters."""
    c = oq.Circuit(n_qubits)
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.ry(oq.Parameter(f"t_{idx}"), q)
            idx += 1
            c = c.rz(oq.Parameter(f"t_{idx}"), q)
            idx += 1
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
    return c


def _finite_difference_fubini_study(
    circuit: oq.Circuit,
    theta: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Central 4th-order-accurate finite-difference Fubini-Study metric via statevector Jacobian."""
    param_names = tuple(circuit.parameters)
    p = len(param_names)

    def _sv(v: np.ndarray) -> np.ndarray:
        bind = {name: float(val) for name, val in zip(param_names, v, strict=True)}
        return np.asarray(statevector(circuit, bind), dtype=np.complex128).reshape(-1)

    psi0 = _sv(theta)
    dim = psi0.shape[0]
    J = np.empty((p, dim), dtype=np.complex128)
    for i in range(p):
        tp1 = theta.copy()
        tm1 = theta.copy()
        tp2 = theta.copy()
        tm2 = theta.copy()
        tp1[i] += eps
        tm1[i] -= eps
        tp2[i] += 2.0 * eps
        tm2[i] -= 2.0 * eps
        # 4th-order central difference: (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)
        J[i] = (-_sv(tp2) + 8.0 * _sv(tp1) - 8.0 * _sv(tm1) + _sv(tm2)) / (12.0 * eps)

    ov = J @ psi0.conj()
    g = np.real(J @ J.conj().T - np.outer(ov, ov.conj()))
    return 0.5 * (g + g.T)


@pytest.mark.parametrize("n_qubits,n_layers", [(4, 3), (6, 2), (8, 2), (10, 2)])
def test_fubini_study_exact_block_diagonal_parity_vs_finite_difference(
    n_qubits: int, n_layers: int
) -> None:
    """Verify < 1e-10 parity vs finite-difference across full, block-diagonal, and diagonal modes."""
    circuit = _build_mixed_gate_circuit(n_qubits, n_layers)
    p = len(circuit.parameters)
    rng = np.random.default_rng(100 + n_qubits)
    theta = rng.uniform(-1.2, 1.2, size=p)
    bind = {name: float(val) for name, val in zip(circuit.parameters, theta, strict=True)}

    g_fd = _finite_difference_fubini_study(circuit, theta)

    # Full exact metric
    g_exact = fubini_study_metric(circuit, bind, mode="exact")
    qfi_exact = quantum_fisher_information(circuit, bind, mode="exact")
    np.testing.assert_allclose(g_exact, g_fd, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(qfi_exact, 4.0 * g_exact, rtol=0.0, atol=1e-14)

    # Exact symmetry and positive semi-definiteness
    np.testing.assert_array_equal(g_exact, g_exact.T)
    evals = np.linalg.eigvalsh(g_exact)
    assert float(evals[0]) >= -1e-10

    # Block-diagonal mode (contiguous blocks of size 2..3)
    blocks: list[tuple[int, ...]] = []
    i = 0
    while i < p:
        sz = min(3, p - i)
        blocks.append(tuple(range(i, i + sz)))
        i += sz
    g_block = fubini_study_metric(circuit, bind, mode="block_diagonal", blocks=blocks)
    np.testing.assert_array_equal(g_block, g_block.T)
    assert float(np.linalg.eigvalsh(g_block)[0]) >= -1e-10
    expected_block = np.zeros_like(g_fd)
    for blk in blocks:
        idx = np.asarray(blk, dtype=np.intp)
        expected_block[np.ix_(idx, idx)] = g_fd[np.ix_(idx, idx)]
    np.testing.assert_allclose(g_block, expected_block, rtol=1e-9, atol=1e-10)

    # Diagonal mode
    g_diag = fubini_study_metric(circuit, bind, mode="diagonal")
    np.testing.assert_array_equal(g_diag, g_diag.T)
    assert float(np.linalg.eigvalsh(g_diag)[0]) >= -1e-10
    np.testing.assert_allclose(g_diag, np.diag(np.diag(g_fd)), rtol=1e-9, atol=1e-10)


def test_fubini_study_parameter_reuse_and_disconnected_components() -> None:
    """Verify exact parity with shared parameters across midpoint and disconnected qubit blocks."""
    a, b, c_p, d = (oq.Parameter(n) for n in ("a", "b", "c", "d"))
    circ = oq.Circuit(4)
    # Component 1: qubits 0, 1 (shares parameter `a` across multiple layers)
    circ = circ.ry(a, 0).rz(b, 1).cx(0, 1).rxx(0.5 * a + 0.3 * b, 0, 1).ry(a, 0)
    # Component 2: qubits 2, 3 (shares parameter `a` with component 1 and has `c`, `d`)
    circ = circ.rx(c_p, 2).ry(d, 3).cz(2, 3).rzz(a - 0.2 * d, 2, 3)

    theta = np.array([0.45, -0.7, 0.3, 1.1], dtype=np.float64)
    bind = {name: float(val) for name, val in zip(circ.parameters, theta, strict=True)}

    g_ref = quantum_metric(circ).matrix(bind)
    g_fd = _finite_difference_fubini_study(circ, theta)
    g_fast = fubini_study_metric(circ, bind, mode="exact")
    g_blk = fubini_study_metric(circ, bind, mode="block_diagonal", blocks=((0, 1), (2, 3)))
    g_diag = fubini_study_metric(circ, bind, mode="diagonal")

    np.testing.assert_allclose(g_fast, g_ref, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(g_fast, g_fd, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(g_blk[:2, :2], g_ref[:2, :2], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(g_blk[2:, 2:], g_ref[2:, 2:], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(g_diag, np.diag(np.diag(g_ref)), rtol=1e-12, atol=1e-13)


def test_qng_natural_gradient_step_direction_and_solver_parity() -> None:
    """Verify QNG optimizer step direction and trajectory match reference metric to < 1e-11."""
    circuit = _build_mixed_gate_circuit(6, 2)
    p = len(circuit.parameters)
    rng = np.random.default_rng(7)
    init = rng.uniform(-0.8, 0.8, size=p)
    obs = oq.PauliString("Z" + "I" * 5)

    qm_ref = quantum_metric(circuit)
    param_names = tuple(circuit.parameters)

    def ref_metric_fn(v: np.ndarray) -> np.ndarray:
        bind = {name: float(val) for name, val in zip(param_names, v, strict=True)}
        return np.asarray(qm_ref.matrix(bind), dtype=np.float64)

    # Exact mode trajectory parity
    opt_fast = QuantumNaturalGradientOptimizer(metric_mode="exact", lr=0.5, damping_init=1e-2)
    opt_ref = QuantumNaturalGradientOptimizer(metric_mode="exact", lr=0.5, damping_init=1e-2)
    res_fast = opt_fast.minimize(circuit, init, observable=obs, max_steps=4)
    res_ref = opt_ref.minimize(
        circuit, init, observable=obs, metric_fn=ref_metric_fn, max_steps=4
    )
    np.testing.assert_allclose(res_fast.params, res_ref.params, rtol=1e-11, atol=1e-11)
    assert res_fast.loss == pytest.approx(res_ref.loss, abs=1e-12)

    # Block-diagonal mode trajectory parity
    blocks = tuple((i, i + 1) if i + 1 < p else (i,) for i in range(0, p, 2))
    opt_blk_fast = QuantumNaturalGradientOptimizer(
        metric_mode="block_diagonal", blocks=blocks, lr=0.5, damping_init=1e-2
    )
    opt_blk_ref = QuantumNaturalGradientOptimizer(
        metric_mode="block_diagonal", blocks=blocks, lr=0.5, damping_init=1e-2
    )
    res_blk_fast = opt_blk_fast.minimize(circuit, init, observable=obs, max_steps=4)
    res_blk_ref = opt_blk_ref.minimize(
        circuit, init, observable=obs, metric_fn=ref_metric_fn, max_steps=4
    )
    np.testing.assert_allclose(res_blk_fast.params, res_blk_ref.params, rtol=1e-11, atol=1e-11)
    assert res_blk_fast.loss == pytest.approx(res_blk_ref.loss, abs=1e-12)

    # Near-singular & indefinite Cholesky fallback check
    g_sing = np.zeros((4, 4), dtype=np.float64)
    g_sing[0, 0] = 1.0
    grad_v = np.array([0.5, -0.3, 0.2, 0.1], dtype=np.float64)
    dx, used_lam, cond = opt_fast._solve_damped_pd(g_sing, grad_v, 1e-4)
    np.testing.assert_allclose((g_sing + used_lam * np.eye(4)) @ dx, grad_v, rtol=1e-12, atol=1e-12)
    assert cond >= 1.0


def test_benchmark_fubini_study_10q_to_12q_speedup() -> None:
    """Measure real wall-clock speedup on 10q-12q variational circuits (60-96 params)."""
    configs = [
        (10, 3),  # 60 params
        (10, 4),  # 80 params
        (12, 4),  # 96 params
    ]
    for nq, nl in configs:
        circ = _build_hea_circuit(nq, nl)
        p = len(circ.parameters)
        rng = np.random.default_rng(42 + nq + nl)
        theta = rng.uniform(-1.0, 1.0, size=p)
        bind = {name: float(val) for name, val in zip(circ.parameters, theta, strict=True)}
        blocks = tuple((i, i + 1) for i in range(0, p, 2))

        qm_old = quantum_metric(circ)
        compiled_exact = CompiledFubiniStudyMetric(circ, mode="exact")
        compiled_blk = CompiledFubiniStudyMetric(circ, mode="block_diagonal", blocks=blocks)
        compiled_diag = CompiledFubiniStudyMetric(circ, mode="diagonal")

        # Warmup + parity check
        g_old = qm_old.matrix(bind)
        g_new = compiled_exact.metric(bind)
        g_blk = compiled_blk.metric(bind)
        g_diag = compiled_diag.metric(bind)
        np.testing.assert_allclose(g_new, g_old, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.diag(g_diag), np.diag(g_old), rtol=1e-12, atol=1e-12)
        for blk in blocks:
            idx = np.asarray(blk, dtype=np.intp)
            np.testing.assert_allclose(g_blk[np.ix_(idx, idx)], g_old[np.ix_(idx, idx)], atol=1e-12)

        t0 = time.perf_counter()
        qm_old.matrix(bind)
        t_old = time.perf_counter() - t0

        t1 = time.perf_counter()
        compiled_exact.metric(bind)
        t_exact = time.perf_counter() - t1

        t2 = time.perf_counter()
        compiled_blk.metric(bind)
        t_blk = time.perf_counter() - t2

        t3 = time.perf_counter()
        compiled_diag.metric(bind)
        t_diag = time.perf_counter() - t3

        speedup_exact = t_old / max(t_exact, 1e-9)
        speedup_blk = t_old / max(t_blk, 1e-9)
        speedup_diag = t_old / max(t_diag, 1e-9)
        print(
            f"\n[{nq}q {nl}L ({p}p)] baseline={1e3 * t_old:.2f}ms | "
            f"exact={1e3 * t_exact:.2f}ms ({speedup_exact:.1f}x) | "
            f"block_2x2={1e3 * t_blk:.2f}ms ({speedup_blk:.1f}x) | "
            f"diagonal={1e3 * t_diag:.2f}ms ({speedup_diag:.1f}x)"
        )
        assert speedup_exact > 2.0
        assert speedup_blk > 5.0
        assert speedup_diag > 5.0
