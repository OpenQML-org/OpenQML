"""Shared execution, bounded metadata ownership and numerical failure contracts."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import openqml as oq
from openqml._contraction_program import ContractionKernel
from openqml._tensor_contraction import TensorNetworkPlan
from openqml._tensor_train import TensorTrainPlan
from openqml._validation import validate_expectations, validate_state
from openqml.compute import RealOps as _Ops
from openqml.finance._array import Ops, admission
from openqml.simulator import _TensorOps
from tests._comparison import arrays_close, arrays_equal, tensors_close

pytestmark = pytest.mark.usefixtures("fresh_kernel")


@pytest.mark.parametrize(
    "options",
    [
        {"max_memory_mb": 0},
        {"max_memory_mb": True},
        {"max_memory_mb": float("inf")},
        {"max_memory_mb": float("nan")},
        {"cache_entries": -1},
        {"cache_entries": True},
        {"cache_entries": 1.5},
        {"cache_bytes": -1},
        {"validation_atol": -1},
        {"validation_rtol": float("nan")},
    ],
)
def test_invalid_policies_fail_before_execution(options):
    with pytest.raises(oq.ValidationError):
        oq.ComputePolicy(**options)


def test_quantum_models_and_finance_share_one_kernel_and_primitive_dispatch(monkeypatch):
    kernel = oq.get_compute_kernel()
    if not (_TensorOps().kernel is _Ops(np.ones(2)).kernel is Ops(np.ones(2)).kernel is kernel):
        pytest.fail("Unexpected result.")
    calls = []
    original = kernel.matmul

    def observed(left, right, **kwargs):
        calls.append((left.shape, right.shape))
        return original(left, right, **kwargs)

    monkeypatch.setattr(kernel, "matmul", observed)
    if not arrays_close(oq.statevector(oq.Circuit(2).h(0).cx(0, 1)), [2**-0.5, 0, 0, 2**-0.5]):
        pytest.fail("Numerical results differ.")
    if not (calls):
        pytest.fail("Unexpected result.")
    first = len(calls)
    plan = TensorNetworkPlan(oq.Circuit(2).h(0).cx(0, 1), (oq.PauliString("ZZ"),))
    if not arrays_close(plan.evaluate(), [1], atol=1e-12):
        pytest.fail("Numerical results differ.")
    if not (len(calls) > first):
        pytest.fail("Unexpected result.")
    if not arrays_close(Ops(np.eye(2)).matmul(np.eye(2), np.ones((2, 1))), 1):
        pytest.fail("Numerical results differ.")


def test_shared_ceiling_applies_to_direct_execution_plans_and_financial_work():
    oq.configure_compute(policy=oq.ComputePolicy(max_memory_mb=0.01))
    if oq.ExecutionOptions(max_memory_mb=100).max_memory_mb != 0.01:
        pytest.fail("Unexpected result.")
    if _TensorOps().kernel is not oq.get_compute_kernel():
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ResourceError):
        oq.statevector(oq.Circuit(12).h(0), max_memory_mb=100)
    with pytest.raises(oq.ResourceError):
        oq.density_matrix(oq.Circuit(7).h(0), max_memory_mb=100)
    with pytest.raises(oq.ResourceError):
        TensorNetworkPlan(oq.Circuit(4).h(0).cx(0, 1), (oq.PauliString("ZZII"),))
    with pytest.raises(oq.ResourceError):
        admission(10_000, max_memory_mb=100)
    # An explicit lower caller budget remains binding.
    with pytest.raises(oq.ResourceError):
        admission(200, max_memory_mb=0.001)


def test_existing_plan_obeys_a_new_ceiling_before_tensor_allocation():
    plan = TensorTrainPlan.from_features(16, 16, bond_dimension=2)
    cores = tuple(np.ones(s) for s in plan.core_shapes)
    oq.configure_compute(policy=oq.ComputePolicy(max_memory_mb=0.001))
    with pytest.raises(oq.ResourceError):
        plan.apply(cores, np.ones((100, 16)))


def test_exact_byte_admission_and_work_limits():
    kernel = oq.get_compute_kernel()
    kernel.admit(64, 1 / 1024)
    with pytest.raises(oq.ResourceError):
        kernel.admit(65, 1 / 1024)
    with pytest.raises(oq.ResourceError):
        kernel.admit(0, work=11, max_work=10)
    for values in ((-1, 16), (1, 0), (True, 16)):
        with pytest.raises(oq.ValidationError):
            kernel.admit(values[0], itemsize=values[1])


@pytest.mark.parametrize("operation", ["matmul", "einsum"])
def test_broadcast_output_is_admitted_before_the_primitive(monkeypatch, operation):
    kernel = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=0.1))
    left, right = np.ones((1000, 1)), np.ones((1, 1000))
    monkeypatch.setattr(np, operation, lambda *a, **k: pytest.fail("Allocated rejected output"))
    with pytest.raises(oq.ResourceError):
        if operation == "matmul":
            kernel.matmul(left, right)
        else:
            kernel.einsum("ij,jk->ik", left, right)


@pytest.mark.parametrize("size", [2, 64])
def test_explicit_numpy_einsum_cannot_discard_ellipsis(size):
    kernel = oq.ComputeKernel()
    x = np.ones((size, 64))
    with pytest.raises(ValueError):
        kernel.einsum("...i,...i->i", x, x)


@pytest.mark.parametrize("rhs_shape", [(3,), (3, 2), (5, 3, 2)])
def test_numpy_solve_broadcasts_shared_rhs_across_batch_axes(rhs_shape):
    matrix = np.arange(1, 5, dtype=float).reshape(4, 1, 1, 1) * np.eye(3)
    rhs = np.arange(np.prod(rhs_shape), dtype=float).reshape(rhs_shape)
    kernel = oq.ComputeKernel()
    result = kernel.solve(matrix, rhs)
    x = result[..., None] if rhs.ndim == 1 else result
    b = rhs[..., None] if rhs.ndim == 1 else rhs
    shape = (4, 5 if rhs.ndim == 3 else 1) + b.shape[-2:]
    np.testing.assert_allclose(matrix @ x, np.broadcast_to(b, shape))
    np.testing.assert_allclose(kernel.factorized_solve(matrix)(rhs), result)


def test_solve_admits_broadcast_factorization_batches_before_lapack(monkeypatch):
    kernel = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=0.1))
    matrix = np.broadcast_to(np.eye(4), (32, 1, 4, 4)).copy()
    rhs = np.ones((1, 32, 4, 2))
    monkeypatch.setattr(np.linalg, "solve", lambda *a: pytest.fail("Allocated rejected solve"))
    with pytest.raises(oq.ResourceError):
        kernel.solve(matrix, rhs)


def test_factored_torch_solve_accounts_for_broadcast_rows():
    torch = pytest.importorskip("torch")
    matrix = torch.eye(2).repeat(32, 1, 1).reshape(32, 1, 2, 2)
    rhs = torch.ones((1, 64, 2, 1))
    solver = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=0.02)).factorized_solve(matrix)
    with pytest.raises(oq.ResourceError, match="workspace"):
        solver(rhs)
    solver = oq.ComputeKernel().factorized_solve(matrix)
    value = solver(rhs)
    if value.shape != (32, 64, 2, 1) or not torch.all(value == 1):
        pytest.fail("The factored solve must return all broadcast rows.")


@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("...ij,...jk->...ik", ((2, 3, 4), (1, 4, 2))),
        ("ii->", ((3, 3),)),
        ("...i,...i->...", ((2, 3), (1, 3))),
        ("ij,jk", ((2, 3), (3, 4))),
        ("ij,kj->ik", ((2, 0), (3, 0))),
    ],
)
def test_budgeted_einsum_matches_numpy_for_broadcast_diagonal_and_empty_axes(equation, shapes):
    kernel = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=1))
    values = tuple(np.ones(s) for s in shapes)
    if not arrays_close(kernel.einsum(equation, *values), np.einsum(equation, *values)):
        pytest.fail("Numerical results differ.")


def test_plans_are_reused_across_calls_without_caching_bound_values():
    kernel = oq.get_compute_kernel()
    a, b = np.arange(4096.0).reshape(64, 64), np.ones((64, 32))
    if not arrays_close(kernel.einsum("ij,jk->ik", a, b), a @ b):
        pytest.fail("Numerical results differ.")
    a[:] = 7
    if not arrays_close(kernel.einsum("ij,jk->ik", a, b), a @ b):
        pytest.fail("Numerical results differ.")
    if kernel.cache_info()["hits"] != 1:
        pytest.fail("Unexpected result.")
    p = ContractionKernel.compile((0, 1), (1, 2), (1,))
    if p is not ContractionKernel.compile((0, 1), (1, 2), (1,)):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError, match="immutable metadata"):
        kernel.plan("bad", (), lambda: a)


def test_cache_is_bounded_under_eviction_and_concurrent_compilation():
    kernel = oq.configure_compute(policy=oq.ComputePolicy(cache_entries=2, cache_bytes=4096))
    builds = []

    def build():
        builds.append(1)
        return ("immutable", 2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(lambda _: kernel.plan("test", (), build), range(32)))
    if len(builds) != 1:
        pytest.fail("Unexpected result.")
    if not (all(v is values[0] for v in values)):
        pytest.fail("Unexpected result.")
    for k in range(10):
        kernel.plan("test", (k,), lambda k=k: (k,))
    info = kernel.cache_info()
    if not (info["entries"] <= 2 and info["bytes"] <= 4096 and info["evictions"] > 0):
        pytest.fail("Unexpected result.")
    kernel.plan("oversized", (), lambda: ("x" * 5000,))
    if not (kernel.cache_info()["bytes"] <= 4096):
        pytest.fail("Unexpected result.")
    kernel.clear_cache()
    if not (kernel.cache_info()["entries"] == kernel.cache_info()["bytes"] == 0):
        pytest.fail("Unexpected result.")


def test_cache_can_be_disabled():
    kernel = oq.ComputeKernel(oq.ComputePolicy(cache_entries=0))
    for _ in range(3):
        kernel.einsum("ij,jk->ik", np.eye(2), np.eye(2))
    if kernel.cache_info()["entries"] != 0:
        pytest.fail("Unexpected result.")


def test_large_finite_budgets_do_not_overflow_contraction_planning():
    kernel = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=1e308))
    if not arrays_equal(kernel.einsum("ij,jk->ik", np.eye(64), np.eye(64)), np.eye(64)):
        pytest.fail("Numerical results differ.")


def test_numeric_failures_are_typed_and_scaled_norms_do_not_overflow():
    kernel = oq.get_compute_kernel()
    if not (np.isfinite(kernel.norm(np.array([1e300, 1e300])))):
        pytest.fail("Unexpected result.")
    if not arrays_close(kernel.norm(np.ones((2, 3)), axis=[1]), np.sqrt(3)):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ValidationError, match="at least two axes"):
        kernel.svd(np.ones(2))
    bounded = oq.ComputeKernel(oq.ComputePolicy(max_memory_mb=1))
    with pytest.raises(oq.ValidationError, match="output axes must be unique"):
        bounded.einsum("ij->ii", np.eye(2))
    for matrix in (np.zeros((2, 2)), np.array([[np.nan, 0], [0, 1]])):
        with pytest.raises(oq.NumericalError):
            kernel.solve(matrix, np.ones(2))
    with pytest.raises(oq.NumericalError):
        kernel.svd(np.array([[float("inf")]]))
    with pytest.raises(oq.BackendError):
        validate_state([1e300, 0], oq.Circuit(1))


def test_provider_validation_uses_shared_scale_aware_tolerances():
    oq.configure_compute(policy=oq.ComputePolicy(validation_atol=1e-9, validation_rtol=1e-7))
    observable = oq.PauliString("Z", coefficient=1e9)
    validate_expectations([[1e9 + 1]], 1, (observable,))
    with pytest.raises(oq.BackendError):
        validate_expectations([[1e9 + 200]], 1, (observable,))
    with pytest.raises(oq.BackendError):
        validate_state([1.000001, 0], oq.Circuit(1))


def test_torch_compile_and_gradients_stay_native():
    torch = pytest.importorskip("torch")
    oq.configure_compute(policy=oq.ComputePolicy(max_memory_mb=1))
    a = torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float64, requires_grad=True)

    def objective(value):
        ops = Ops(value)
        result = ops.solve(value, torch.ones((2, 1), dtype=value.dtype))
        return ops.einsum("ij,ij->", result, result)

    compiled = torch.compile(objective, backend="eager", fullgraph=True)
    expected, actual = objective(a), compiled(a)
    if not tensors_close(actual, expected):
        pytest.fail("Numerical results differ.")
    if not tensors_close(torch.autograd.grad(actual, a)[0], torch.autograd.grad(expected, a)[0]):
        pytest.fail("Numerical results differ.")
    invalid = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float64)
    if torch.isfinite(compiled(invalid)):
        pytest.fail("Raw Torch graph returned a finite value for an invalid system.")
    checked = oq.compile_compute(objective, backend="torch", compiler="eager", fullgraph=True)
    with pytest.raises(oq.NumericalError):
        checked(invalid)


def test_jax_jit_and_gradients_stay_native():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    oq.configure_compute(policy=oq.ComputePolicy(max_memory_mb=1))

    def objective(value):
        ops = Ops(value)
        solved = ops.solve(value, jnp.ones((2, 1), dtype=value.dtype))
        return ops.einsum("ij,ij->", solved, solved)

    a = jnp.diag(jnp.array([2.0, 3.0]))
    if not arrays_close(jax.jit(objective)(a), 1 / 4 + 1 / 9, rtol=1e-6):
        pytest.fail("Numerical results differ.")
    if not (bool(jnp.isfinite(jax.jit(jax.grad(objective))(a)).all())):
        pytest.fail("Unexpected result.")
    bad = jax.jit(objective)(jnp.diag(jnp.array([float("nan"), 1.0])))
    if bool(jnp.isfinite(bad)):
        pytest.fail("Unexpected result.")


def test_jax_vmap_with_closed_over_device_values_preserves_transforms():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    weights = jnp.ones(3)
    ops = _TensorOps("jax", weights)

    def function(row):
        return (ops.array(row, real_value=True) * weights).sum()

    value = jnp.ones((2, 3))
    if not arrays_close(jax.vmap(function)(value), [3, 3]):
        pytest.fail("Numerical results differ.")
    if not arrays_close(jax.grad(lambda x: jax.vmap(function)(x).sum())(value), 1):
        pytest.fail("Numerical results differ.")


def test_hybrid_classical_projections_preserve_torch_autocast():
    torch = pytest.importorskip("torch")
    plan = oq.HybridArchitecture(
        2,
        1,
        hidden_features=4,
        depth=1,
        quantum=oq.QuantumCellSpec(num_qubits=2),
        projection_policy="dense",
        rematerialize=False,
    )
    model = plan.build("torch", backend="torch", device="cpu", dtype=torch.float32)
    value = torch.ones((3, 2))
    reference = model(value).detach()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(value)
    if not tensors_close(result.float(), reference, atol=0.03, rtol=0.03):
        pytest.fail("Numerical results differ.")
    result.square().sum().backward()
    if not (
        all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    ):
        pytest.fail("Unexpected result.")


def test_hybrid_projections_accept_jax_mixed_precision_inputs():
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    plan = oq.HybridArchitecture(2, 1, hidden_features=4, depth=1, projection_policy="dense")
    values = {name: jnp.asarray(value) for name, value in plan.initial_parameters(5).items()}
    result = plan.evaluate(
        values, jnp.ones((3, 2), dtype=jnp.bfloat16), backend="jax", active_depth=0
    )
    if not (bool(jnp.isfinite(result).all())):
        pytest.fail("Unexpected result.")


def test_automatic_resource_capacity_inherits_nested_container_limits(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import psutil

    from openqml.compute import kernel
    from openqml.compute.kernel import _cgroup_available_memory, resolve_memory_budget_bytes
    from openqml.ir._serialization import resolve_operation_limit

    gib = 2**30
    files = {
        "/proc/self/cgroup": "0::/team/work",
        "/sys/fs/cgroup/memory.max": str(8 * gib),
        "/sys/fs/cgroup/memory.current": str(gib),
        "/sys/fs/cgroup/team/memory.max": str(2 * gib),
        "/sys/fs/cgroup/team/memory.current": str(gib // 2),
    }

    def read(path, *args, **kwargs):
        key = path.as_posix()
        if key not in files:
            raise FileNotFoundError(key)
        return files[key]

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=100 * gib))
    if _cgroup_available_memory(100 * gib) != 3 * gib // 2:
        pytest.fail("Parent cgroup memory limit was ignored.")
    monkeypatch.setattr(kernel, "_available_memory", lambda: _cgroup_available_memory(100 * gib))
    if resolve_memory_budget_bytes() != 3 * gib // 4:
        pytest.fail("Automatic budget did not follow container availability.")
    if resolve_operation_limit() <= 100_000 or resolve_operation_limit(25) != 25:
        pytest.fail("Operation capacity must follow resources or the caller's explicit limit.")


def test_automatic_simulation_memory_is_shared_and_observes_available_ram(monkeypatch):
    import openqml.compute.kernel as kernel
    from openqml import Circuit, ExecutionOptions, estimate_resources, statevector
    from openqml.sim import dense
    from openqml.sim.router import RouterConfig

    class ReachedAllocation(Exception):
        pass

    def allocation(*args, **kwargs):
        raise ReachedAllocation

    monkeypatch.setattr(dense, "_initial_state", allocation)
    monkeypatch.setattr(kernel, "_available_memory", lambda: 2 * 2**30)
    if ExecutionOptions().max_memory_mb != 1024 or RouterConfig().max_memory_mb != 1024:
        pytest.fail("Automatic execution and router budgets diverge.")
    if not estimate_resources(Circuit(23)).within_statevector_policy:
        pytest.fail("The former fixed budget still rejects an admissible state.")
    with pytest.raises(ReachedAllocation):
        statevector(Circuit(23), backend="numpy")
    monkeypatch.setattr(kernel, "_available_memory", lambda: 2**28)
    if ExecutionOptions().max_memory_mb != 128:
        pytest.fail("Available memory changes were not observed.")
    with pytest.raises(oq.ResourceError):
        statevector(Circuit(23), backend="numpy")
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=64)):
        if ExecutionOptions().max_memory_mb != 64:
            pytest.fail("The configured policy was ignored.")


def test_nonlinux_memory_discovery_does_not_read_linux_resource_paths(monkeypatch):
    from types import SimpleNamespace

    import psutil

    from openqml.compute import kernel

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=123456))
    with monkeypatch.context() as platform:
        platform.setattr(kernel.sys, "platform", "win32")
        platform.setattr(
            kernel,
            "_cgroup_available_memory",
            lambda _: pytest.fail("Linux cgroup reader requested on Windows."),
        )
        if kernel._available_memory() != 123456:
            pytest.fail("Host availability was not used on Windows.")


@pytest.mark.parametrize(
    "membership,mountinfo,memory_files,expected",
    [
        (
            "0::/team/job/rank",
            r"12 1 0:12 /team /isolated/cgroup\040memory rw - cgroup2 cgroup rw"
            "\n13 1 0:13 /unrelated /other rw - cgroup2 cgroup rw",
            {
                "/isolated/cgroup memory/memory.max": "900",
                "/isolated/cgroup memory/memory.current": "100",
                "/isolated/cgroup memory/job/memory.max": "500",
                "/isolated/cgroup memory/job/memory.current": "380",
                "/other/memory.max": "5",
                "/other/memory.current": "0",
            },
            120,
        ),
        (
            "3:cpu:/group\n5:memory:/job/rank",
            "10 1 0:10 /job /custom/mem rw - cgroup cgroup rw,memory",
            {
                "/custom/mem/memory.limit_in_bytes": "1000",
                "/custom/mem/memory.usage_in_bytes": "200",
                "/custom/mem/rank/memory.limit_in_bytes": "200",
                "/custom/mem/rank/memory.usage_in_bytes": "20",
            },
            180,
        ),
        (
            "0::/worker",
            "10 1 0:10 /host/namespace /container/cgroup rw - cgroup2 cgroup rw",
            {
                "/container/cgroup/memory.max": "max",
                "/container/cgroup/memory.current": "100",
                "/container/cgroup/worker/memory.max": "0",
                "/container/cgroup/worker/memory.current": "0",
            },
            0,
        ),
    ],
)
def test_memory_discovery_uses_mounted_cgroup_hierarchies(
    monkeypatch, membership, mountinfo, memory_files, expected
):
    from pathlib import Path

    from openqml.compute.kernel import _cgroup_available_memory

    files = {
        "/proc/self/cgroup": membership,
        "/proc/self/mountinfo": mountinfo,
        **memory_files,
    }

    def read(path, *args, **kwargs):
        value = files.get(path.as_posix())
        if value is None:
            raise FileNotFoundError(path)
        return value

    monkeypatch.setattr(Path, "read_text", read)
    assert _cgroup_available_memory(10000) == expected


def test_numpy_tensor_plans_and_equation_parser_share_byte_ceiling():
    from openqml.compute.kernel import ComputeKernel, ComputePolicy

    # Small tensor contractions still perform valid work whether caching is
    # disabled or the plans compete for a very small shared cache.
    shapes = ((2, 3, 4), (4, 5))
    a = np.arange(np.prod(shapes[0]), dtype=float).reshape(shapes[0])
    b = np.arange(np.prod(shapes[1]), dtype=float).reshape(shapes[1])
    expected = np.tensordot(a, b, axes=1)
    for cache_bytes in (0, 256, 16384):
        kernel = ComputeKernel(ComputePolicy(max_memory_mb=1, cache_bytes=cache_bytes))
        for _ in range(2):
            np.testing.assert_allclose(kernel.tensordot(a, b, axes=1), expected)
            np.testing.assert_allclose(kernel.einsum("ijk,kl->ijl", a, b), expected)
        info = kernel.cache_info()
        assert info["bytes"] <= cache_bytes
        if cache_bytes == 16384:
            assert info["entries"] == 2 and info["hits"] >= 2
        else:
            assert info["entries"] == 0
        kernel.clear_cache()
        assert kernel.cache_info()["entries"] == 0


def test_scoped_waveform_clear_does_not_retain_inflight_or_remove_other_plans():
    from threading import Event

    kernel = oq.ComputeKernel(oq.ComputePolicy(cache_bytes=16384))
    started, release = Event(), Event()

    def table(value):
        result = np.full(10, value, dtype=float)
        result.flags.writeable = False
        return result

    def slow():
        started.set()
        assert release.wait(timeout=5)
        return table(1)

    unrelated = kernel.plan("other-domain", (1,), lambda: (42,))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(kernel._waveform_table, "Square", (10,), slow)
        try:
            assert started.wait(timeout=5)
            kernel._clear_waveform_cache()
            current = kernel._waveform_table("Square", (10,), lambda: table(2))
        finally:
            release.set()
        np.testing.assert_array_equal(pending.result(timeout=5), np.ones(10))
    assert kernel._waveform_table("Square", (10,), lambda: table(3)) is current
    assert kernel._waveform_cache_info()["Square"]["hits"] == 1
    assert kernel._waveform_cache_info()["Square"]["misses"] == 1
    assert kernel.plan("other-domain", (1,), lambda: None) is unrelated
    kernel._clear_waveform_cache()
    assert kernel._waveform_cache_info()["Square"]["currsize"] == 0
    assert kernel.cache_info()["entries"] == 1
