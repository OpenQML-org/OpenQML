"""Regression tests for contraction, plan cache, native geometry, QNG metric, and runtime costs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.native_geometry import (
    _collect_qgt_cpu,
    _fast_cpu_matvec,
    native_matvec,
    native_natural_gradient,
)
from openqml.autodiff.qng import CompiledFubiniStudyMetric
from openqml.compute._contraction import clear_contraction_cache, contract
from openqml.compute.kernel import ComputePolicy, _PlanCache
from openqml.ir.core import Circuit, ClassicalCondition
from openqml.runtime.costs import (
    CircuitResourceEstimate,
    _flatten_operations,
    clear_cost_caches,
    estimate_circuit_resources,
)


def test_contraction_broadcast_extent_preserved_after_unary_pre_reduction():
    clear_contraction_cache()
    rng = np.random.default_rng(11)

    a = rng.standard_normal((1, 4, 3))
    b = rng.standard_normal((5, 2))
    expected = np.einsum("bik,bj->ij", a, b)
    actual = contract("bik,bj->ij", a, b)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    a_rep = rng.standard_normal((1, 4, 4, 3))
    expected_rep = np.einsum("biik,bj->ij", a_rep, b)
    actual_rep = contract("biik,bj->ij", a_rep, b)
    assert actual_rep.shape == expected_rep.shape
    np.testing.assert_allclose(actual_rep, expected_rep, rtol=1e-12, atol=1e-12)

    c = rng.standard_normal((5, 2, 6))
    expected_3 = np.einsum("bik,bj,bjl->il", a, b, c)
    actual_3 = contract("bik,bj,bjl->il", a, b, c)
    assert actual_3.shape == expected_3.shape
    np.testing.assert_allclose(actual_3, expected_3, rtol=1e-12, atol=1e-12)


def test_contraction_intra_operand_repeated_indices_reject_mismatched_one_and_n():
    clear_contraction_cache()

    with pytest.raises(ValueError, match="Inconsistent dimension sizes"):
        contract("ii->", np.ones((1, 4)))

    with pytest.raises(ValueError, match="Inconsistent dimension sizes"):
        contract("ii->i", np.ones((4, 1)))

    with pytest.raises(ValueError, match="Inconsistent dimension sizes"):
        contract("iij,jk->ik", np.ones((1, 3, 2)), np.ones((2, 4)))

    with pytest.raises(ValueError, match="Inconsistent dimension sizes"):
        contract("ij,jjk->ik", np.ones((2, 3)), np.ones((3, 1, 4)))

    # Cross-operand broadcasting and equal repeated indices remain valid.
    x = np.arange(12, dtype=np.float64).reshape(1, 12)
    y = np.arange(36, dtype=np.float64).reshape(3, 12)
    np.testing.assert_allclose(contract("ij,ij->ij", x, y), np.einsum("ij,ij->ij", x, y))
    np.testing.assert_allclose(contract("ii->", np.eye(4)), 4.0)


def test_plan_cache_bounded_and_type_distinct_keys():
    cache = _PlanCache(ComputePolicy(cache_entries=4, cache_bytes=1 << 20))

    assert cache.get_direct((1,), lambda: "int_plan") == "int_plan"
    assert cache.get_direct((True,), lambda: "bool_plan") == "bool_plan"
    assert cache.get_direct((1.0,), lambda: "float_plan") == "float_plan"

    assert cache.get_direct((1,), lambda: "unexpected") == "int_plan"
    assert cache.get_direct((True,), lambda: "unexpected") == "bool_plan"
    assert cache.get_direct((1.0,), lambda: "unexpected") == "float_plan"

    for i in range(64):
        assert cache.get_direct(("eq", i), lambda i=i: f"plan_{i}") == f"plan_{i}"

    info = cache.info()
    assert info["entries"] <= 4
    assert len(cache.values) <= 4
    if hasattr(cache, "_direct"):
        assert len(cache._direct) <= 4


def _broadcast_test_plan():
    a, b, c = oq.Parameter("a"), oq.Parameter("b"), oq.Parameter("c")
    circuit = (
        oq.Circuit(3)
        .ry(a, 0)
        .cx(0, 1)
        .rz(b, 1)
        .cx(1, 2)
        .rx(c, 2)
        .ry(a * b, 0)
    )
    return oq.quantum_metric(circuit, parameters=("a", "b", "c"))


def test_native_geometry_cpu_fast_paths_broadcast_shape_one_numpy():
    plan = _broadcast_test_plan()
    rng = np.random.default_rng(42)
    vec = rng.normal(size=3)
    grad = rng.normal(size=3)

    a_val = np.array([0.35], dtype=np.float64)
    b_batch = np.array([0.1, -0.4, 0.7, 0.25], dtype=np.float64)
    c_val = np.array([-0.6], dtype=np.float64)
    mass_full = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float64)
    mass_sparse = np.array([0.0, 0.6, 0.0, 0.4], dtype=np.float64)

    for mass in (mass_full, mass_sparse):
        # Mixed shape-(1,) and shape-(B,) bindings
        local_bcast = {"a": a_val, "b": b_batch, "c": c_val}
        local_tiled = {
            "a": np.broadcast_to(a_val, (4,)).copy(),
            "b": b_batch,
            "c": np.broadcast_to(c_val, (4,)).copy(),
        }
        mv_bcast = _fast_cpu_matvec(plan, local_bcast, vec, mass, sample_chunk_size=2)
        mv_tiled = _fast_cpu_matvec(plan, local_tiled, vec, mass, sample_chunk_size=2)
        np.testing.assert_allclose(mv_bcast, mv_tiled, rtol=1e-12, atol=1e-12)

        qgt_bcast = _collect_qgt_cpu(plan, local_bcast, mass)
        qgt_tiled = _collect_qgt_cpu(plan, local_tiled, mass)
        np.testing.assert_allclose(qgt_bcast, qgt_tiled, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mv_bcast, qgt_bcast @ vec, rtol=1e-12, atol=1e-12)

        # All shape-(1,) bindings with batched mass
        all_one = {"a": a_val, "b": np.array([0.2], dtype=np.float64), "c": c_val}
        all_scalar = {"a": np.asarray(0.35), "b": np.asarray(0.2), "c": np.asarray(-0.6)}
        np.testing.assert_allclose(
            _fast_cpu_matvec(plan, all_one, vec, mass),
            _fast_cpu_matvec(plan, all_scalar, vec, mass),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            _collect_qgt_cpu(plan, all_one, mass),
            _collect_qgt_cpu(plan, all_scalar, mass),
            rtol=1e-12,
            atol=1e-12,
        )

    # Unbatched mass with shape-(1,) bindings
    unbatched_mass = np.asarray(1.0, dtype=np.float64)
    all_one = {"a": a_val, "b": np.array([0.2], dtype=np.float64), "c": c_val}
    all_scalar = {"a": np.asarray(0.35), "b": np.asarray(0.2), "c": np.asarray(-0.6)}
    np.testing.assert_allclose(
        _fast_cpu_matvec(plan, all_one, vec, unbatched_mass),
        _fast_cpu_matvec(plan, all_scalar, vec, unbatched_mass),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _collect_qgt_cpu(plan, all_one, unbatched_mass),
        _collect_qgt_cpu(plan, all_scalar, unbatched_mass),
        rtol=1e-12,
        atol=1e-12,
    )




def test_native_geometry_broadcast_shape_one_torch():
    torch = pytest.importorskip("torch")
    plan = _broadcast_test_plan()
    vec = torch.tensor([0.5, -0.3, 0.8], dtype=torch.float64)
    grad = torch.tensor([0.2, 0.4, -0.1], dtype=torch.float64)
    mass = torch.tensor([0.25, 0.25, 0.5, 0.0], dtype=torch.float64)

    bindings_bcast = {
        "a": torch.tensor([0.35], dtype=torch.float64),
        "b": torch.tensor([0.1, -0.4, 0.7, 0.25], dtype=torch.float64),
        "c": torch.tensor([-0.6], dtype=torch.float64),
    }
    bindings_tiled = {
        "a": torch.full((4,), 0.35, dtype=torch.float64),
        "b": bindings_bcast["b"],
        "c": torch.full((4,), -0.6, dtype=torch.float64),
    }

    mv_bcast = native_matvec(plan, bindings_bcast, vec, sample_weights=mass)
    mv_tiled = native_matvec(plan, bindings_tiled, vec, sample_weights=mass)
    torch.testing.assert_close(mv_bcast, mv_tiled, rtol=1e-11, atol=1e-11)

    ng_bcast = native_natural_gradient(
        plan, bindings_bcast, grad, damping=1e-3, sample_weights=mass
    )
    ng_tiled = native_natural_gradient(
        plan, bindings_tiled, grad, damping=1e-3, sample_weights=mass
    )
    torch.testing.assert_close(ng_bcast.direction, ng_tiled.direction, rtol=1e-11, atol=1e-11)


def test_native_geometry_broadcast_shape_one_jax():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)

    plan = _broadcast_test_plan()
    vec = jnp.array([0.5, -0.3, 0.8], dtype=jnp.float64)
    grad = jnp.array([0.2, 0.4, -0.1], dtype=jnp.float64)
    mass = jnp.array([0.25, 0.25, 0.5, 0.0], dtype=jnp.float64)

    bindings_bcast = {
        "a": jnp.array([0.35], dtype=jnp.float64),
        "b": jnp.array([0.1, -0.4, 0.7, 0.25], dtype=jnp.float64),
        "c": jnp.array([-0.6], dtype=jnp.float64),
    }
    bindings_tiled = {
        "a": jnp.full((4,), 0.35, dtype=jnp.float64),
        "b": bindings_bcast["b"],
        "c": jnp.full((4,), -0.6, dtype=jnp.float64),
    }

    mv_bcast = native_matvec(plan, bindings_bcast, vec, backend="jax", sample_weights=mass)
    mv_tiled = native_matvec(plan, bindings_tiled, vec, backend="jax", sample_weights=mass)
    np.testing.assert_allclose(np.asarray(mv_bcast), np.asarray(mv_tiled), rtol=1e-11, atol=1e-11)

    ng_bcast = native_natural_gradient(
        plan, bindings_bcast, grad, backend="jax", damping=1e-3, sample_weights=mass
    )
    ng_tiled = native_natural_gradient(
        plan, bindings_tiled, grad, backend="jax", damping=1e-3, sample_weights=mass
    )
    np.testing.assert_allclose(
        np.asarray(ng_bcast.direction), np.asarray(ng_tiled.direction), rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("mode", ["exact", "block_diagonal", "diagonal"])
def test_compiled_fubini_study_metric_thread_safe(mode):
    c = oq.Circuit(4)
    idx = 0
    for _ in range(3):
        for q in range(4):
            c = c.ry(oq.Parameter(f"t_{idx}"), q)
            idx += 1
            c = c.rz(oq.Parameter(f"t_{idx}"), q)
            idx += 1
        for q in range(3):
            c = c.cx(q, q + 1)

    blocks = ((0, 1, 2, 3), (4, 5, 6, 7), tuple(range(8, idx))) if mode == "block_diagonal" else None
    compiled = CompiledFubiniStudyMetric(c, mode=mode, blocks=blocks)

    rng = np.random.default_rng(777)
    thetas = [rng.uniform(-1.5, 1.5, size=idx) for _ in range(16)]
    references = [compiled.metric(theta) for theta in thetas]

    def _eval(job_idx: int):
        sample_idx = job_idx % len(thetas)
        return sample_idx, compiled.metric(thetas[sample_idx])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_eval, range(64)))

    for sample_idx, got in results:
        np.testing.assert_allclose(got, references[sample_idx], rtol=1e-12, atol=1e-12)


def test_runtime_costs_flatten_and_estimate_control_flow_circuits():
    clear_cost_caches()

    true_branch = Circuit(2, num_clbits=1).x(1).cx(0, 1)
    false_branch = Circuit(2, num_clbits=1).rz(0.5, 1)
    if_else_circuit = (
        Circuit(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), true_branch, false_branch)
    )

    flat_if = _flatten_operations(if_else_circuit.operations)
    op_names_if = [op.name for op in flat_if]
    assert "if_else" in op_names_if
    assert "x" in op_names_if
    assert "cx" in op_names_if
    assert "rz" in op_names_if

    est_if = estimate_circuit_resources(if_else_circuit)
    assert isinstance(est_if, CircuitResourceEstimate)
    assert est_if.measurement_count == 1
    assert est_if.two_qubit_gates >= 1
    assert est_if.gate_count >= 4

    inner_if = Circuit(2, num_clbits=1).if_else(
        ClassicalCondition((0,), 1),
        Circuit(2, num_clbits=1).t(1),
    )
    loop_body = Circuit(2, num_clbits=1).h(0).cx(0, 1).measure(0, 0).compose(inner_if)
    while_circuit = (
        Circuit(2, num_clbits=1)
        .x(0)
        .measure(0, 0)
        .while_loop(ClassicalCondition((0,), 1), loop_body)
    )

    flat_while = _flatten_operations(while_circuit.operations)
    op_names_while = [op.name for op in flat_while]
    assert "while_loop" in op_names_while
    assert "t" in op_names_while

    est_while = estimate_circuit_resources(while_circuit)
    assert isinstance(est_while, CircuitResourceEstimate)
    assert est_while.t_count == 1
    assert est_while.two_qubit_gates == 1
    assert est_while.measurement_count == 2
