"""Memory-admitted parameter-grid streaming and native derivative equivalence."""

import numpy as np
import pytest

import openqml as oq
from openqml._tensor_contraction import TensorNetworkPlan
from tests._comparison import arrays_close, arrays_equal, tensors_close

pytestmark = pytest.mark.usefixtures("release_compilations")


def plans():
    c = oq.Circuit(3).ry(oq.Parameter("a"), 0).rxx(oq.Parameter("b"), 0, 1).cx(1, 2)
    obs = (oq.PauliString("ZZZ"), oq.PauliString("XII"))
    base = TensorNetworkPlan(c, obs)
    budget = (base._metadata_bytes + 10 * (base.working_bytes - base._metadata_bytes)) / 2**20
    return base, TensorNetworkPlan(c, obs, max_memory_mb=budget)


def test_tight_runtime_budget_rejects_one_row_but_empty_stream_does_no_work():
    plan, _ = plans()
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=1e-6)):
        if plan.batch_capacity != 0:
            pytest.fail("Unexpected result.")
        with pytest.raises(oq.ResourceError):
            plan.evaluate({"a": 0.1, "b": 0.2})
        result, report = plan.evaluate(
            {"a": np.empty((2, 0)), "b": 0.2}, batch_chunk_size=1, return_report=True
        )
        if result.shape != (2, 0, 2):
            pytest.fail("Unexpected result.")
        if not (report["contractions_executed"] == report["slices_evaluated"] == 0):
            pytest.fail("Unexpected result.")


def test_broadcast_grid_chunks_and_tail_match_dense_batch_without_grid_materialization():
    base, limited = plans()
    binding = {"a": np.linspace(-0.4, 0.4, 7)[:, None], "b": np.linspace(-0.3, 0.3, 9)[None]}
    with pytest.raises(oq.ResourceError):
        limited.evaluate(binding)
    expected = base.evaluate(binding)
    actual, report = limited.evaluate(binding, batch_chunk_size=5, return_report=True)
    if not (actual.shape == (7, 9, 2) and report["chunks"] >= 13):
        pytest.fail("Unexpected result.")
    if not arrays_close(actual, expected, atol=2e-14):
        pytest.fail("Numerical results differ.")
    chunks = list(limited.iter_evaluate(binding, batch_chunk_size=4))
    if not (all(len(c) <= 4 for c in chunks) and len(chunks[-1]) == 3):
        pytest.fail("Unexpected result.")
    if not arrays_close(np.concatenate(chunks), expected.reshape(63, 2), atol=2e-14):
        pytest.fail("Numerical results differ.")


def test_constant_scalar_and_empty_batch_streams():
    p = TensorNetworkPlan(oq.Circuit(1), (oq.PauliString("I"),))
    value = p.evaluate(batch_shape=(3, 4), batch_chunk_size=5)
    if not arrays_equal(value, np.ones((3, 4, 1))):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(p.evaluate(batch_chunk_size=2), [1]):
        pytest.fail("Numerical results differ.")
    if p.evaluate(batch_shape=(0, 3), batch_chunk_size=2).shape != (0, 3, 1):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        p.evaluate(batch_chunk_size=0)


def test_torch_streaming_gradients_hessians_and_shared_scalar_weights():
    torch = pytest.importorskip("torch")
    base, limited = plans()
    a = torch.tensor([[-0.2], [0.3]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[0.1, 0.4, 0.5]], dtype=torch.float64, requires_grad=True)

    def evaluate(x, w):
        return limited.evaluate({"a": x, "b": w}, backend="torch", like=x, batch_chunk_size=2)

    if not tensors_close(evaluate(a, b), base.evaluate({"a": a, "b": b}, backend="torch", like=a)):
        pytest.fail("Numerical results differ.")
    if not (torch.autograd.gradcheck(evaluate, (a, b))):
        pytest.fail("Unexpected result.")
    if not (torch.autograd.gradgradcheck(evaluate, (a, b))):
        pytest.fail("Unexpected result.")


def test_jax_streaming_jit_vmap_and_hessian():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    base, limited = plans()

    def objective(v, current, chunk):
        values = current.evaluate(
            {"a": v[:, None], "b": jnp.array([[0.1, 0.3, 0.4]])},
            backend="jax",
            like=v,
            batch_chunk_size=chunk,
        )
        return (values * values).sum()

    v = jnp.array([-0.2, 0.3])

    def scalar(x):
        return objective(x, limited, 2)

    def reference(x):
        return objective(x, base, None)

    if not arrays_close(jax.jit(scalar)(v), reference(v), atol=2e-6):
        pytest.fail("Numerical results differ.")
    if not arrays_close(jax.hessian(scalar)(v), jax.hessian(reference)(v), atol=5e-6):
        pytest.fail("Numerical results differ.")
