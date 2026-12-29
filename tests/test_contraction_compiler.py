"""Exact tree surgery, slice-aware common subtrees and native derivative contracts."""

import numpy as np
import pytest

import openqml as q
from openqml._contraction_program import ContractionKernel
from openqml._tensor_contraction import TensorNetworkPlan
from openqml.simulator import _TensorOps
from tests._comparison import arrays_close, arrays_equal, tensors_close

pytestmark = pytest.mark.usefixtures("release_compilations")


def circuit(seed=1, n=6, depth=6):
    rng = np.random.default_rng(seed)
    builder = q.CircuitBuilder(n)
    for _ in range(depth):
        for j in range(n):
            builder.ry(float(rng.normal()), j)
        order = rng.permutation(n)
        for a, b in zip(order[::2], order[1::2], strict=True):
            builder.rxx(float(rng.normal()), int(a), int(b))
    return builder.build()


@pytest.mark.parametrize("seed", range(4))
def test_portfolio_reduces_arithmetic_and_preserves_independent_dense_values(seed):
    c, obs = circuit(seed), (q.PauliString("ZZZZZZ"), q.PauliString("XYZXYZ"))
    greedy = TensorNetworkPlan(c, obs, max_memory_mb=256)
    optimized = TensorNetworkPlan(c, obs, optimizer="portfolio", max_memory_mb=256)
    before = sum(g[6] for g in greedy._graphs)
    after = sum(g[6] for g in optimized._graphs)
    if not (after < before):
        pytest.fail("Unexpected result.")
    expected = q.expectations(c, obs, backend="numpy")
    if not arrays_close(optimized.evaluate(), expected, atol=3e-14):
        pytest.fail("Numerical results differ.")
    if (
        optimized.to_dict()
        != TensorNetworkPlan(c, obs, optimizer="portfolio", max_memory_mb=256).to_dict()
    ):
        pytest.fail("Unexpected result.")
    if not (optimized.working_bytes <= optimized.max_memory_mb * 2**20):
        pytest.fail("Unexpected result.")


def test_compiled_gemm_handles_noncontiguous_modes_and_broadcast_batches():
    rng = np.random.default_rng(3)
    left = rng.normal(size=(2, 1, 2, 2, 2)) + 1j * rng.normal(size=(2, 1, 2, 2, 2))
    right = rng.normal(size=(1, 3, 2, 2, 2)) + 1j * rng.normal(size=(1, 3, 2, 2, 2))
    kernel = ContractionKernel.compile((3, 1, 4), (2, 4, 1), (1, 4))
    actual = kernel.apply(left, right, _TensorOps("numpy"))
    expected = np.einsum("...abc,...dcb->...ad", left, right)
    if not arrays_close(actual, expected, atol=3e-14):
        pytest.fail("Numerical results differ.")
    scalar = ContractionKernel.compile((), (), ())
    if scalar.apply(np.asarray(2j), np.asarray(3j), _TensorOps("numpy")) != -6:
        pytest.fail("Unexpected result.")


def shared_circuit():
    a, b = q.Parameter("a"), q.Parameter("b")
    c = q.Circuit(4).ry(a, 0).ry(a, 1).rxx(b, 0, 1).ry(a, 2).cx(1, 2).cx(2, 3)
    obs = (q.PauliString("ZZZZ"), q.PauliString("ZIII"), q.PauliString("XXII"))
    return c, obs


def test_demand_reuse_skips_subtrees_and_never_keeps_previous_bindings():
    c, obs = shared_circuit()
    baseline = TensorNetworkPlan(c, obs)
    reused = TensorNetworkPlan(c, obs, optimizer="portfolio", reuse_intermediates=True)
    for angle in (0.2, -0.4, 0.7):
        bindings = {"a": np.array([angle, angle + 0.1]), "b": 0.3}
        expected, first = baseline.evaluate(bindings, return_report=True)
        actual, report = reused.evaluate(bindings, return_report=True)
        if not arrays_close(actual, expected, atol=2e-14):
            pytest.fail("Numerical results differ.")
        if not (report["subtree_cache_hits"] > 0):
            pytest.fail("Unexpected result.")
        if not (report["contractions_executed"] < first["contractions_executed"]):
            pytest.fail("Unexpected result.")
        if not (0 < report["cache_peak_bytes"] <= report["cache_budget_bytes"]):
            pytest.fail("Unexpected result.")


@pytest.mark.parametrize("reuse", [False, True])
def test_portfolio_slicing_preserves_every_assignment_under_memory_pressure(reuse):
    c = circuit(0, n=10, depth=8)
    obs = (q.PauliString("Z" * 10), q.PauliString("X" + "Z" * 9))
    whole = TensorNetworkPlan(c, obs, max_memory_mb=64, max_flops=10**11)
    budget = (whole._metadata_bytes + 0.55 * (whole.working_bytes - whole._metadata_bytes)) / 2**20
    sliced = TensorNetworkPlan(
        c,
        obs,
        optimizer="portfolio",
        reuse_intermediates=reuse,
        max_memory_mb=budget,
        max_slices=256,
        max_flops=10**11,
    )
    if not (any(len(g[4]) for g in sliced._graphs)):
        pytest.fail("Unexpected result.")
    actual, report = sliced.evaluate(return_report=True)
    if not arrays_close(actual, q.expectations(c, obs, backend="numpy"), atol=2e-13):
        pytest.fail("Numerical results differ.")
    if report["slices_evaluated"] != sum(1 << len(g[4]) for g in sliced._graphs):
        pytest.fail("Unexpected result.")
    if not (sliced.working_bytes <= budget * 2**20):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("rematerialize", [False, True])
def test_torch_reused_subtree_gradients_hessians_and_report_snapshot(rematerialize):
    torch = pytest.importorskip("torch")
    c, obs = shared_circuit()
    plan = TensorNetworkPlan(
        c,
        obs,
        optimizer="portfolio",
        reuse_intermediates=True,
        rematerialize=rematerialize,
    )
    values = torch.tensor([0.2, 0.4], dtype=torch.float64, requires_grad=True)

    def evaluate(v):
        return plan.evaluate({"a": v[0], "b": v[1]}, backend="torch", like=v)

    if not (torch.autograd.gradcheck(evaluate, (values,))):
        pytest.fail("Unexpected result.")
    if not (torch.autograd.gradgradcheck(evaluate, (values,))):
        pytest.fail("Unexpected result.")
    actual, report = plan.evaluate(
        {"a": values[0], "b": values[1]},
        backend="torch",
        like=values,
        return_report=True,
    )
    snapshot = dict(report)
    gradient = torch.autograd.grad(actual.square().sum(), values)[0]
    reference = TensorNetworkPlan(c, obs).evaluate(
        {"a": values[0], "b": values[1]},
        backend="torch",
        like=values,
    )
    if not tensors_close(
        gradient, torch.autograd.grad(reference.square().sum(), values)[0], atol=1e-13, rtol=1e-12
    ):
        pytest.fail("Numerical results differ.")
    if snapshot != report:
        pytest.fail("Unexpected result.")


def test_jax_reuse_jit_vmap_hessian_and_rematerialization():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    c, obs = shared_circuit()
    plan = TensorNetworkPlan(
        c, obs, optimizer="portfolio", reuse_intermediates=True, rematerialize=True
    )
    dense = TensorNetworkPlan(c, obs)

    def evaluate(v, current):
        return current.evaluate({"a": v[0], "b": v[1]}, backend="jax", like=v).sum()

    value = jnp.asarray([0.2, 0.4])

    def scalar(v):
        return evaluate(v, plan)

    def reference(v):
        return evaluate(v, dense)

    if not arrays_close(jax.jit(scalar)(value), reference(value), atol=2e-6):
        pytest.fail("Numerical results differ.")
    if not arrays_close(jax.hessian(scalar)(value), jax.hessian(reference)(value), atol=5e-6):
        pytest.fail("Numerical results differ.")
    batch = jnp.stack((value, value + 0.1))
    if not arrays_close(jax.jit(jax.vmap(scalar))(batch), jax.vmap(reference)(batch), atol=2e-6):
        pytest.fail("Numerical results differ.")


def test_cache_eviction_changes_work_only(monkeypatch):
    from openqml._contraction_reuse import ContractionReuse

    original = ContractionReuse.__init__
    monkeypatch.setattr(ContractionReuse, "__init__", lambda self, budget: original(self, 400))
    c, obs = shared_circuit()
    plan = TensorNetworkPlan(c, obs, optimizer="portfolio", reuse_intermediates=True)
    binding = {"a": 0.5, "b": -0.4}
    actual, report = plan.evaluate(binding, return_report=True)
    if not arrays_close(actual, q.expectations(c, obs, binding, backend="numpy"), atol=2e-14):
        pytest.fail("Numerical results differ.")
    if not (report["cache_peak_bytes"] <= 400):
        pytest.fail("Unexpected result.")


def test_portfolio_and_reporting_controls_are_admitted():
    c, obs = shared_circuit()
    with pytest.raises(q.ResourceError, match="max_work"):
        TensorNetworkPlan(c, obs, optimizer="portfolio", max_work=20)
    plan = TensorNetworkPlan(q.Circuit(1), (q.PauliString("I"),), optimizer="portfolio")
    result, report = plan.evaluate(return_report=True)
    if not arrays_equal(result, [1]):
        pytest.fail("Numerical results differ.")
    if report["contractions_executed"] != 0:
        pytest.fail("Unexpected result.")
    with pytest.raises(q.ValidationError, match="return_report"):
        plan.evaluate(return_report=1)


def test_depth_first_peak_matches_all_child_orders_and_slicing_uses_live_schedule():
    from openqml.compute._contraction import _greedy, _profile, _step
    from openqml.compute._contraction_path import _emit, _tree, depth_first, slice_index

    labels = (
        (0, 3, 5),
        (1, 6, 9, 10, 11),
        (6, 8),
        (0, 3, 4, 5, 7, 8, 12),
        (2, 4, 11),
        (1, 2, 7, 10, 12),
        (9,),
    )
    steps = _greedy(labels, lambda n: None)
    children, root = _tree(labels, steps)
    original = _emit(labels, children, root, _step)
    best = depth_first(labels, steps, _step)

    def peak(bits):
        tree = {
            key: ((b, a) if bits >> i & 1 else (a, b))
            for i, (key, (a, b)) in enumerate(children.items())
        }
        return _profile(labels, _emit(labels, tree, root, _step))[0]

    expected = min(peak(mask) for mask in range(1 << len(children)))
    if not (_profile(labels, best)[0] == expected < _profile(labels, original)[0]):
        pytest.fail("Unexpected result.")
    if _profile(labels, best)[1] != _profile(labels, original)[1]:
        pytest.fail("Unexpected result.")

    labels = (
        (1, 3, 4, 10),
        (5,),
        (3, 5, 8, 11, 12),
        (0, 1, 6),
        (2, 8, 9, 10),
        (0, 2, 7, 9, 12),
        (4, 6, 7, 11),
    )
    steps = _greedy(labels, lambda n: None)
    rows = list(labels) + [s[-1] for s in steps]

    def cost(digit):
        def strip(row):
            return tuple(x for x in row if x != digit)

        projected = [(a, b, *(strip(row) for row in data)) for a, b, *data in steps]
        return _profile([strip(row) for row in labels], projected)[:2]

    chosen = slice_index(labels, steps, rows, 0, 16, lambda n: None)
    if cost(chosen) != min(cost(k) for row in labels for k in row):
        pytest.fail("Unexpected result.")


def test_slicing_capacity_is_derived_from_memory_and_work_not_a_fixed_count():
    c = circuit(0, n=10, depth=8)
    obs = (q.PauliString("Z" * 10),)
    whole = TensorNetworkPlan(c, obs, max_memory_mb=64, max_flops=10**12)
    budget = (whole._metadata_bytes + 0.32 * (whole.working_bytes - whole._metadata_bytes)) / 2**20
    plan = TensorNetworkPlan(c, obs, max_memory_mb=budget, max_flops=10**12)
    slice_count = 1 << len(plan._graphs[0][4])
    if not (slice_count > 64 and plan.working_bytes <= budget * 2**20):
        pytest.fail("Expected the memory-constrained plan to use more than 64 slices.")
    actual, report = plan.evaluate(return_report=True)
    if not arrays_close(actual, q.expectations(c, obs, backend="numpy"), atol=2e-13):
        pytest.fail("Numerical results differ.")
    if report["slices_evaluated"] != slice_count:
        pytest.fail("Not all slice assignments were evaluated.")
    with pytest.raises(q.ResourceError, match="max_slices"):
        TensorNetworkPlan(c, obs, max_memory_mb=budget, max_slices=64, max_flops=10**12)
