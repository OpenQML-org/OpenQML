"""Correctness and performance tests for native quantum geometry routines."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.native_geometry import (
    _collect_qgt_cpu,
    _polar_mix,
    native_matvec,
    native_natural_gradient,
    spectral_step,
)


def _hardware_efficient_ansatz(num_qubits: int, num_layers: int):
    circuit = oq.Circuit(num_qubits)
    names = []
    for layer in range(num_layers):
        for qubit in range(num_qubits):
            p_ry = oq.Parameter(f"ry_{layer}_{qubit}")
            p_rz = oq.Parameter(f"rz_{layer}_{qubit}")
            names.extend([p_ry.name, p_rz.name])
            circuit = circuit.ry(p_ry, qubit).rz(p_rz, qubit)
        for qubit in range(num_qubits - 1):
            circuit = circuit.cx(qubit, qubit + 1)
    return circuit, tuple(names)


def _nonlinear_factorized_plan():
    a, b, c, phase = (oq.Parameter(n) for n in ("a", "b", "c", "phase"))
    circuit = (
        oq.Circuit(5)
        .ry(a * b, 0)
        .cx(0, 1)
        .rz(a.sin() + b, 1)
        .rx(a, 0)
        .ry(c, 3)
        .cx(3, 4)
        .rz(b * c, 4)
        .with_global_phase(phase)
    )
    return oq.quantum_metric(circuit, parameters=("a", "b", "c", "phase"))


def test_lazy_imports_do_not_load_ml_frameworks():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.autodiff\n"
        "import openqml.autodiff.native_geometry\n"
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}\n"
        "leaked = sorted(forbidden.intersection(sys.modules))\n"
        "assert not leaked, f'Unexpected eager imports: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("num_qubits,num_layers", [(4, 2), (6, 2), (8, 1)])
def test_qgt_and_native_matvec_exact_equivalence_torch(num_qubits, num_layers):
    torch = pytest.importorskip("torch")
    circuit, names = _hardware_efficient_ansatz(num_qubits, num_layers)
    plan = oq.quantum_metric(circuit, parameters=names)
    rng = np.random.default_rng(100 + num_qubits)
    vals = rng.uniform(-1.2, 1.2, len(names))
    vec = rng.normal(size=len(names))

    bindings_np = {name: float(val) for name, val in zip(names, vals, strict=True)}
    ref_matrix = plan.matrix(bindings_np)
    ref_matvec = ref_matrix @ vec

    fast_qgt = _collect_qgt_cpu(
        plan,
        {name: np.asarray(val, dtype=np.float64) for name, val in bindings_np.items()},
        np.asarray(1.0, dtype=np.float64),
    )
    np.testing.assert_allclose(fast_qgt, ref_matrix, rtol=1e-12, atol=1e-12)

    bindings_t = {name: torch.tensor(val, dtype=torch.float64) for name, val in bindings_np.items()}
    vec_t = torch.tensor(vec, dtype=torch.float64)
    actual_mv = native_matvec(plan, bindings_t, vec_t, backend="torch").numpy()
    np.testing.assert_allclose(actual_mv, ref_matvec, rtol=1e-12, atol=1e-12)


def test_nonlinear_shared_parameters_and_global_phase_nullspace():
    torch = pytest.importorskip("torch")
    plan = _nonlinear_factorized_plan()
    bindings_np = {"a": 0.45, "b": -0.35, "c": 0.72, "phase": 1.1}
    vec = np.array([0.3, -0.5, 0.2, 0.9], dtype=np.float64)
    ref_matrix = plan.matrix(bindings_np)

    bindings_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in bindings_np.items()}
    vec_t = torch.tensor(vec, dtype=torch.float64)

    mv = native_matvec(plan, bindings_t, vec_t, backend="torch").numpy()
    np.testing.assert_allclose(mv, ref_matrix @ vec, rtol=1e-12, atol=1e-12)
    assert abs(mv[-1]) < 1e-14

    damping = 0.05
    res = native_natural_gradient(
        plan, bindings_t, vec_t, backend="torch", damping=damping, tolerance=1e-10
    )
    expected = np.linalg.solve(ref_matrix + damping * np.eye(4), vec)
    assert bool(res.converged)
    np.testing.assert_allclose(res.direction.numpy(), expected, rtol=1e-12, atol=1e-12)
    assert float(res.residual_norm) < 1e-12


def test_native_natural_gradient_metric_scale_reducer_and_zero_grad():
    torch = pytest.importorskip("torch")
    circuit, names = _hardware_efficient_ansatz(4, 2)
    plan = oq.quantum_metric(circuit, parameters=names)
    rng = np.random.default_rng(2026)
    vals = rng.uniform(-1.0, 1.0, len(names))
    grad = rng.normal(size=len(names))
    bindings_np = {n: float(v) for n, v in zip(names, vals, strict=True)}
    bindings_t = {n: torch.tensor(v, dtype=torch.float64) for n, v in bindings_np.items()}
    grad_t = torch.tensor(grad, dtype=torch.float64)
    ref_matrix = plan.matrix(bindings_np)

    scale, damping = 2.5, 0.02
    res_scaled = native_natural_gradient(
        plan, bindings_t, grad_t, backend="torch", metric_scale=scale, damping=damping
    )
    expected_scaled = np.linalg.solve(scale * ref_matrix + damping * np.eye(len(names)), grad)
    assert bool(res_scaled.converged)
    np.testing.assert_allclose(res_scaled.direction.numpy(), expected_scaled, rtol=1e-12, atol=1e-12)

    # Custom reducer scales the metric product by 0.5
    res_reduced = native_natural_gradient(
        plan,
        bindings_t,
        grad_t,
        backend="torch",
        damping=damping,
        metric_reducer=lambda x: 0.5 * x,
        tolerance=1e-10,
    )
    expected_reduced = np.linalg.solve(0.5 * ref_matrix + damping * np.eye(len(names)), grad)
    assert bool(res_reduced.converged)
    np.testing.assert_allclose(res_reduced.direction.numpy(), expected_reduced, rtol=1e-9, atol=1e-9)

    # Zero gradient returns zero direction cleanly
    res_zero = native_natural_gradient(
        plan, bindings_t, torch.zeros_like(grad_t), backend="torch", damping=damping
    )
    assert bool(res_zero.converged)
    assert int(res_zero.iterations) == 0
    np.testing.assert_array_equal(res_zero.direction.numpy(), np.zeros(len(names)))


def test_batched_weighted_samples_and_chunking_equivalence():
    torch = pytest.importorskip("torch")
    a, b, x = (oq.Parameter(n) for n in ("a", "b", "x"))
    circuit = oq.Circuit(4).ry(a + x.log(), 0).cx(0, 1).rx(a * b, 1).cx(1, 2).rz(b, 2).cx(2, 3).ry(a, 3)
    plan = oq.quantum_metric(circuit, parameters=("a", "b"))

    features = np.linspace(0.4, 2.0, 9)
    weights = np.array([0.0, 1.5, 0.5, 0.0, 2.0, 1.0, 3.0, 0.25, 1.75])
    norm_w = weights / weights.sum()
    vec = np.array([0.35, -0.65], dtype=np.float64)

    ref_metric = sum(
        w * plan.matrix({"a": 0.3, "b": -0.25, "x": float(feat)})
        for feat, w in zip(features, norm_w, strict=True)
    )
    bindings_t = {
        "a": torch.tensor(0.3, dtype=torch.float64),
        "b": torch.tensor(-0.25, dtype=torch.float64),
        "x": torch.tensor(features, dtype=torch.float64),
    }
    w_t = torch.tensor(weights, dtype=torch.float64)
    v_t = torch.tensor(vec, dtype=torch.float64)

    for chunk in (None, 2, 4):
        mv = native_matvec(
            plan, bindings_t, v_t, backend="torch", sample_weights=w_t, sample_chunk_size=chunk
        ).numpy()
        np.testing.assert_allclose(mv, ref_metric @ vec, rtol=1e-12, atol=1e-12)

        ng = native_natural_gradient(
            plan,
            bindings_t,
            v_t,
            backend="torch",
            sample_weights=w_t,
            sample_chunk_size=chunk,
            damping=0.05,
        )
        expected_ng = np.linalg.solve(ref_metric + 0.05 * np.eye(2), vec)
        assert bool(ng.converged)
        np.testing.assert_allclose(ng.direction.numpy(), expected_ng, rtol=1e-12, atol=1e-12)


def test_batched_polar_mix_and_spectral_step_equivalence_and_gradcheck():
    torch = pytest.importorskip("torch")
    from openqml.sim.dense import _TensorOps

    # Multiple contiguous identical blocks + trailing distinct block
    shapes = ((2, 2), (2, 2), (2, 2), (1, 4))
    total = sum(a * b for a, b in shapes)
    rng = np.random.default_rng(77)
    vec_np = rng.normal(size=total)
    # Include a repeated-singular-value identity block in slot 1
    vec_np[4:8] = np.array([1.0, 0.0, 0.0, 1.0])

    v_t = torch.tensor(vec_np, dtype=torch.float64, requires_grad=True)
    ops_t = _TensorOps("torch", v_t)

    # Reference block-by-block SVD polar mixing
    ref_parts = []
    start = 0
    mixing = 0.35
    for a, b in shapes:
        mat = vec_np[start : start + a * b].reshape((a, b))
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        active = s > 2.220446049250313e-16 * max(a, b) * s.max()
        polar = (u * active[None, :]) @ vh
        scaled = polar * np.linalg.norm(mat) / np.sqrt(active.sum())
        ref_parts.append(((1 - mixing) * mat + mixing * scaled).reshape(-1))
        start += a * b
    expected = np.concatenate(ref_parts)

    actual = _polar_mix(v_t, shapes, mixing, ops_t, "torch")
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(lambda x: _polar_mix(x, shapes, mixing, ops_t, "torch"), (v_t,))

    # End-to-end spectral_step with multi-block shapes
    circuit, names = _hardware_efficient_ansatz(4, 2)  # 16 params
    plan = oq.quantum_metric(circuit, parameters=names)
    vals = rng.uniform(-0.8, 0.8, 16)
    bindings_t = {n: torch.tensor(float(v), dtype=torch.float64) for n, v in zip(names, vals, strict=True)}
    g_t = torch.tensor(rng.normal(size=16), dtype=torch.float64, requires_grad=True)
    res = spectral_step(
        plan,
        bindings_t,
        g_t,
        block_shapes=((2, 2), (2, 2), (2, 2), (2, 2)),
        mixing=0.25,
        learning_rate=0.05,
        max_step_norm=0.2,
        damping=0.05,
        backend="torch",
    )
    assert bool(res.natural.converged)
    grad_g = torch.autograd.grad(res.step.sum(), g_t)[0]
    assert torch.isfinite(grad_g).all()


def test_jax_eager_jit_and_grad_equivalence():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    plan = _nonlinear_factorized_plan()
    bindings_np = {"a": 0.3, "b": 0.4, "c": -0.2, "phase": 0.7}
    vec_np = np.array([0.2, -0.4, 0.3, 0.8], dtype=np.float32)
    ref_matrix = plan.matrix(bindings_np)

    bindings_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in bindings_np.items()}
    vec_j = jnp.asarray(vec_np, dtype=jnp.float32)

    # Eager JAX
    mv_eager = np.asarray(native_matvec(plan, bindings_j, vec_j, backend="jax"))
    np.testing.assert_allclose(mv_eager, ref_matrix @ vec_np, rtol=1e-5, atol=1e-6)

    ng_eager = native_natural_gradient(plan, bindings_j, vec_j, backend="jax", damping=0.05)
    expected_ng = np.linalg.solve(ref_matrix + 0.05 * np.eye(4), vec_np)
    assert bool(ng_eager.converged)
    np.testing.assert_allclose(np.asarray(ng_eager.direction), expected_ng, rtol=1e-5, atol=1e-6)

    # JIT + grad JAX
    @jax.jit
    def jit_ng_sum(g):
        return native_natural_gradient(plan, bindings_j, g, backend="jax", damping=0.05).direction.sum()

    grad_g = np.asarray(jax.grad(jit_ng_sum)(vec_j))
    expected_grad = np.linalg.solve(ref_matrix + 0.05 * np.eye(4), np.ones(4))
    np.testing.assert_allclose(grad_g, expected_grad, rtol=2e-4, atol=2e-4)


def test_performance_native_geometry_benchmarks():
    torch = pytest.importorskip("torch")
    circuit, names = _hardware_efficient_ansatz(6, 2)
    plan = oq.quantum_metric(circuit, parameters=names)
    rng = np.random.default_rng(42)
    vals = rng.uniform(-1.0, 1.0, len(names))
    bindings_t = {n: torch.tensor(float(v), dtype=torch.float64) for n, v in zip(names, vals, strict=True)}
    vec_t = torch.tensor(rng.normal(size=len(names)), dtype=torch.float64)

    # Warmup
    native_matvec(plan, bindings_t, vec_t, backend="torch")
    native_natural_gradient(plan, bindings_t, vec_t, backend="torch", damping=1e-2)

    t0 = time.perf_counter()
    for _ in range(5):
        native_matvec(plan, bindings_t, vec_t, backend="torch")
    mv_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        res = native_natural_gradient(plan, bindings_t, vec_t, backend="torch", damping=1e-2)
    ng_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    assert bool(res.converged)
    assert mv_ms < 250.0, f"6q native_matvec regressed: {mv_ms:.2f}ms"
    assert ng_ms < 250.0, f"6q native_natural_gradient regressed: {ng_ms:.2f}ms"
