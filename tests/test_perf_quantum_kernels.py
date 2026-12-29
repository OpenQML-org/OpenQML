"""Performance and numerical parity tests for batched BLAS quantum kernels."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.qml.kernels import (
    FidelityQuantumKernel,
    ProjectedQuantumKernel,
    QuantumGeometricKernelAligner,
    QuantumNeuralTangentKernel,
    _bloch_observables,
    kernel_diagnostics,
    qkta_loss,
    quantum_advantage_diagnostic,
)
from openqml.sim.dense import expectations, statevector


def _build_feature_map(n_qubits: int, *, with_weights: bool = False):
    c = oq.Circuit(n_qubits)
    f_params = [f"x{q}" for q in range(n_qubits)]
    w_params = [f"w{q}" for q in range(n_qubits)] if with_weights else []
    for q in range(n_qubits):
        c = c.ry(oq.Parameter(f_params[q]), q)
        c = c.rz(oq.Parameter(f_params[q]), q)
    for q in range(n_qubits - 1):
        c = c.cx(q, q + 1)
    if with_weights:
        for q in range(n_qubits):
            c = c.ry(oq.Parameter(w_params[q]), q)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
    for q in range(n_qubits):
        c = c.rx(oq.Parameter(f_params[q]), q)
    return c, f_params, w_params


def _pairwise_fidelity_reference(
    circuit: oq.Circuit,
    feature_params: list[str],
    weight_params: list[str],
    X_a: np.ndarray,
    X_b: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    w = np.zeros(len(weight_params), dtype=np.float64) if weights is None else np.asarray(weights)

    def _sv(row: np.ndarray) -> np.ndarray:
        mapping = {feature_params[j]: float(row[j]) for j in range(len(feature_params))}
        for j, name in enumerate(weight_params):
            mapping[name] = float(w[j])
        return np.asarray(statevector(circuit.bind(mapping)), dtype=np.complex128)

    states_a = [_sv(X_a[i]) for i in range(X_a.shape[0])]
    if X_b is None:
        n = len(states_a)
        K = np.ones((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                ov = np.vdot(states_a[i], states_a[j])
                fid = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
                K[i, j] = fid
                K[j, i] = fid
        return K
    states_b = [_sv(X_b[j]) for j in range(X_b.shape[0])]
    K = np.empty((len(states_a), len(states_b)), dtype=np.float64)
    for i, sa in enumerate(states_a):
        for j, sb in enumerate(states_b):
            ov = np.vdot(sa, sb)
            K[i, j] = float(min(1.0, max(0.0, ov.real * ov.real + ov.imag * ov.imag)))
    return K


def _pairwise_pqk_reference(
    circuit: oq.Circuit,
    feature_params: list[str],
    weight_params: list[str],
    X_a: np.ndarray,
    X_b: np.ndarray | None = None,
    *,
    weights: np.ndarray | None = None,
    bandwidth: np.ndarray | None = None,
    gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.zeros(len(weight_params), dtype=np.float64) if weights is None else np.asarray(weights)
    bw = (
        np.full(len(feature_params), 1.0 / np.sqrt(max(1, circuit.num_qubits)), dtype=np.float64)
        if bandwidth is None
        else np.asarray(bandwidth, dtype=np.float64)
    )
    obs = _bloch_observables(circuit.num_qubits)

    def _phi(X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], len(obs)), dtype=np.float64)
        for i in range(X.shape[0]):
            mapping = {
                feature_params[j]: float(X[i, j] * bw[j]) for j in range(len(feature_params))
            }
            for j, name in enumerate(weight_params):
                mapping[name] = float(w[j])
            out[i] = np.asarray(expectations(circuit.bind(mapping), obs), dtype=np.float64)
        return out

    phi_a = _phi(X_a)
    phi_b = phi_a if X_b is None else _phi(X_b)
    K = np.empty((phi_a.shape[0], phi_b.shape[0]), dtype=np.float64)
    for i in range(phi_a.shape[0]):
        for j in range(phi_b.shape[0]):
            diff = phi_a[i] - phi_b[j]
            K[i, j] = float(np.exp(-0.5 * gamma * float(np.dot(diff, diff))))
    if X_b is None:
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return phi_a, K


def test_fidelity_kernel_symmetric_and_rectangular_parity() -> None:
    rng = np.random.default_rng(101)
    c, fp, wp = _build_feature_map(5, with_weights=True)
    w = rng.uniform(-1.0, 1.0, size=len(wp))
    X = rng.uniform(-np.pi, np.pi, size=(14, 5))
    Y = rng.uniform(-np.pi, np.pi, size=(9, 5))

    fk = FidelityQuantumKernel(c, fp, wp)
    K_sym = fk.gram(X, weights=w)
    K_sym_self = fk.gram(X, X, weights=w)
    K_rect = fk.gram(X, Y, weights=w)

    K_sym_ref = _pairwise_fidelity_reference(c, fp, wp, X, None, w)
    K_rect_ref = _pairwise_fidelity_reference(c, fp, wp, X, Y, w)

    assert np.max(np.abs(K_sym - K_sym_ref)) < 1e-12
    assert np.max(np.abs(K_sym_self - K_sym_ref)) < 1e-12
    assert np.max(np.abs(K_rect - K_rect_ref)) < 1e-12
    assert np.all(np.diag(K_sym) == 1.0)
    assert np.allclose(K_sym, K_sym.T, atol=0.0)
    assert float(np.min(np.linalg.eigvalsh(K_sym))) >= -1e-10


def test_fidelity_kernel_mps_rectangular_parity() -> None:
    rng = np.random.default_rng(202)
    c, fp, _ = _build_feature_map(4, with_weights=False)
    X = rng.uniform(-np.pi, np.pi, size=(6, 4))
    Y = rng.uniform(-np.pi, np.pi, size=(5, 4))

    fk_dense = FidelityQuantumKernel(c, fp, backend="dense")
    fk_mps = FidelityQuantumKernel(c, fp, backend="mps", max_bond_dimension=16)

    assert np.max(np.abs(fk_mps.gram(X) - fk_dense.gram(X))) < 1e-12
    assert np.max(np.abs(fk_mps.gram(X, Y) - fk_dense.gram(X, Y))) < 1e-12


def test_pqk_features_symmetric_rectangular_and_chunked_parity() -> None:
    rng = np.random.default_rng(303)
    c, fp, wp = _build_feature_map(5, with_weights=True)
    w = rng.uniform(-0.8, 0.8, size=len(wp))
    bw = rng.uniform(0.3, 1.2, size=len(fp))
    X = rng.uniform(-np.pi, np.pi, size=(12, 5))
    Y = rng.uniform(-np.pi, np.pi, size=(7, 5))

    pqk = ProjectedQuantumKernel(c, fp, wp, init_bandwidth=bw, gamma=1.7)
    phi_x = pqk.features(X, weights=w, bandwidth=bw)
    K_sym = pqk.gram(X, weights=w, bandwidth=bw)
    K_sym_self = pqk.gram(X, X, weights=w, bandwidth=bw)
    K_rect = pqk.gram(X, Y, weights=w, bandwidth=bw)
    K_chunk = pqk.gram(X, Y, weights=w, bandwidth=bw, chunk_size=4)

    phi_ref, K_sym_ref = _pairwise_pqk_reference(
        c, fp, wp, X, None, weights=w, bandwidth=bw, gamma=1.7
    )
    _, K_rect_ref = _pairwise_pqk_reference(c, fp, wp, X, Y, weights=w, bandwidth=bw, gamma=1.7)

    assert np.max(np.abs(phi_x - phi_ref)) < 1e-12
    assert np.max(np.abs(K_sym - K_sym_ref)) < 1e-12
    assert np.max(np.abs(K_sym_self - K_sym_ref)) < 1e-12
    assert np.max(np.abs(K_rect - K_rect_ref)) < 1e-12
    assert np.max(np.abs(K_chunk - K_rect_ref)) < 1e-12
    assert np.all(np.diag(K_sym) == 1.0)
    assert np.allclose(K_sym, K_sym.T, atol=0.0)
    assert float(np.min(np.linalg.eigvalsh(K_sym))) >= -1e-10


def test_qkta_loss_and_alignment_utilities_parity() -> None:
    rng = np.random.default_rng(404)
    c, fp, wp = _build_feature_map(4, with_weights=True)
    X = rng.uniform(-np.pi, np.pi, size=(16, 4))
    y = np.where(np.sin(X[:, 0] + X[:, 1]) >= 0.0, 1.0, -1.0)

    fk = FidelityQuantumKernel(c, fp, wp)
    K = fk.gram(X)

    # Verify qkta_loss matches explicit O(N^2) Y = outer(y, y) formula
    for centered in (True, False):
        val = qkta_loss(K, y, centered=centered)
        Y = np.outer(y, y)
        Km = K.copy()
        if centered:
            Km = Km - Km.mean(axis=0, keepdims=True) - Km.mean(axis=1, keepdims=True) + Km.mean()
            Y = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
        ref = -float(np.sum(Km * Y)) / float(np.sqrt(np.sum(Km * Km) * np.sum(Y * Y)) + 1e-12)
        assert abs(val - ref) < 1e-14

    # Verify fidelity and PQK QKTA optimization run cleanly and improve/preserve alignment
    res_fid = fk.optimize_alignment(X[:10], y[:10], steps=5, lr=0.1)
    assert res_fid.gram.shape == (10, 10)
    assert float(np.min(np.linalg.eigvalsh(res_fid.gram))) >= -1e-10
    assert res_fid.alignment >= res_fid.history[0] - 1e-6

    pqk = ProjectedQuantumKernel(c, fp, wp, gamma=1.0)
    res_pqk = pqk.optimize_alignment(X[:10], y[:10], steps=5, lr=0.1)
    assert res_pqk.gram.shape == (10, 10)
    assert float(np.min(np.linalg.eigvalsh(res_pqk.gram))) >= -1e-10
    assert res_pqk.alignment >= res_pqk.history[0] - 1e-6

    # Verify kernel_diagnostics, quantum_advantage_diagnostic, and aligner
    K_pqk_full = pqk.gram(X)
    diag = kernel_diagnostics(K, y, gram_c=K_pqk_full)
    assert diag.min_eigenvalue >= -1e-10
    adv = quantum_advantage_diagnostic(K, K_pqk_full, y)
    assert np.isfinite(adv.geometric_difference)

    c_no_w, fp_no_w, _ = _build_feature_map(4, with_weights=False)
    aligner = QuantumGeometricKernelAligner(
        c_no_w, fp_no_w, gamma_grid=(0.5, 1.0), ridge_grid=(1e-2,)
    )
    rep = aligner.fit(X, y)
    preds = aligner.predict(X[:5])
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))
    assert rep.selected_kernel in {"projected_quantum", "classical_rbf"}


def test_edge_cases_and_fallbacks() -> None:
    rng = np.random.default_rng(505)
    # 1. Unused feature param + N=1
    c = oq.Circuit(2).ry(oq.Parameter("x0"), 0).cx(0, 1)
    X1 = rng.uniform(-1.0, 1.0, size=(1, 2))
    fk = FidelityQuantumKernel(c, ("x0", "x1"))
    pqk = ProjectedQuantumKernel(c, ("x0", "x1"))
    assert fk.gram(X1).shape == (1, 1)
    assert fk.gram(X1)[0, 0] == 1.0
    assert pqk.gram(X1).shape == (1, 1)
    assert pqk.gram(X1)[0, 0] == 1.0

    # 2. Constant (0-parameter) circuit
    c_const = oq.Circuit(2).h(0).cx(0, 1)
    X4 = rng.uniform(-1.0, 1.0, size=(4, 2))
    fk_c = FidelityQuantumKernel(c_const, ("x0", "x1"))
    pqk_c = ProjectedQuantumKernel(c_const, ("x0", "x1"))
    assert np.allclose(fk_c.gram(X4), np.ones((4, 4)), atol=1e-14)
    assert np.allclose(pqk_c.gram(X4), np.ones((4, 4)), atol=1e-14)

    # 3. Classical shadows fallback preserved
    c_sh = oq.Circuit(2).ry(oq.Parameter("x0"), 0).rz(oq.Parameter("x1"), 1).cx(0, 1)
    pqk_sh = ProjectedQuantumKernel(c_sh, ("x0", "x1"), use_shadows=True, shadow_samples=64, seed=7)
    K_sh = pqk_sh.gram(X4)
    assert K_sh.shape == (4, 4)
    assert np.all(np.diag(K_sh) == 1.0)

    # 4. Natural QNTK batched Fubini-Study metric parity
    c_ntk, fp_ntk, wp_ntk = _build_feature_map(3, with_weights=True)
    obs = oq.PauliString("ZII")
    ntk = QuantumNeuralTangentKernel(c_ntk, fp_ntk, wp_ntk, obs)
    X_ntk = rng.uniform(-1.0, 1.0, size=(6, 3))
    w_ntk = rng.uniform(-0.5, 0.5, size=3)
    K_nq = ntk.gram(X_ntk, weights=w_ntk, natural=True)
    assert K_nq.shape == (6, 6)
    assert float(np.min(np.linalg.eigvalsh(K_nq))) >= -1e-10


def test_lazy_imports_preserved() -> None:
    code = (
        "import sys; "
        "import openqml.qml.kernels as k; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'jax' not in sys.modules, 'jax eagerly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed: {proc.stderr}"


@pytest.mark.parametrize("n_samples", [64, 128])
def test_benchmark_blas_speedup_n8(n_samples: int) -> None:
    rng = np.random.default_rng(777 + n_samples)
    n_qubits = 8
    c, fp, _ = _build_feature_map(n_qubits, with_weights=False)
    X = rng.uniform(-np.pi, np.pi, size=(n_samples, n_qubits))

    fk = FidelityQuantumKernel(c, fp)
    pqk = ProjectedQuantumKernel(c, fp, gamma=1.0)

    # Warmup
    _ = fk.gram(X[:4])
    _ = pqk.gram(X[:4])

    t0 = time.perf_counter()
    K_fid_ref = _pairwise_fidelity_reference(c, fp, [], X)
    t_fid_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    K_fid_opt = fk.gram(X)
    t_fid_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, K_pqk_ref = _pairwise_pqk_reference(c, fp, [], X, gamma=1.0)
    t_pqk_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    K_pqk_opt = pqk.gram(X)
    t_pqk_opt = time.perf_counter() - t0

    assert np.max(np.abs(K_fid_opt - K_fid_ref)) < 1e-12
    assert np.max(np.abs(K_pqk_opt - K_pqk_ref)) < 1e-12
    assert np.all(np.diag(K_fid_opt) == 1.0)
    assert float(np.min(np.linalg.eigvalsh(K_fid_opt))) >= -1e-10
    assert float(np.min(np.linalg.eigvalsh(K_pqk_opt))) >= -1e-10

    fid_speedup = t_fid_ref / max(t_fid_opt, 1e-9)
    pqk_speedup = t_pqk_ref / max(t_pqk_opt, 1e-9)
    print(
        f"\n[n=8, N={n_samples}] "
        f"Fidelity: ref={t_fid_ref * 1e3:.2f}ms opt={t_fid_opt * 1e3:.2f}ms ({fid_speedup:.1f}x) | "
        f"PQK: ref={t_pqk_ref * 1e3:.2f}ms opt={t_pqk_opt * 1e3:.2f}ms ({pqk_speedup:.1f}x)"
    )
    assert fid_speedup > 2.0
    assert pqk_speedup > 5.0


def test_fidelity_kernel_routes_multisite_gates_and_tiles_gram(monkeypatch):
    from openqml.compute import kernel
    from openqml.sim._mps import _canonical_mps_layout

    x = oq.Parameter("x")
    circuit = oq.Circuit(5).ry(x, 4).h(1).ccx(4, 1, 0).cswap(0, 4, 2).rz(x, 2)
    dense = FidelityQuantumKernel(circuit, ("x",), backend="dense")
    mps = FidelityQuantumKernel(circuit, ("x",), backend="mps")
    a = np.linspace(0.1, 1.1, 7)[:, None]
    b = np.linspace(-0.4, 0.4, 5)[:, None]
    expected = dense.gram(a, b)
    sym = dense.gram(a)
    profile = _canonical_mps_layout(circuit.bind({"x": 0.1}), None, 1 << 30)
    budget = 8 * 7 * 7 + profile["workspace_bytes"] + 3 * profile["resident_bytes"]
    monkeypatch.setattr(kernel, "resolve_memory_budget_bytes", lambda: budget)
    calls = []
    real_states = mps._mps_states

    def states(rows, weights, *, budget):
        calls.append(len(rows))
        return real_states(rows, weights, budget=budget)

    monkeypatch.setattr(mps, "_mps_states", states)
    np.testing.assert_allclose(mps.gram(a, b), expected, atol=1e-12)
    np.testing.assert_allclose(mps.gram(a), sym, atol=1e-12)
    assert max(calls) < len(a)
