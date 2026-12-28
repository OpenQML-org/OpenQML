"""Share exact native simulation across learning, finance and conversion APIs."""

import numpy as np
import pytest

import openqml as oq
from openqml.finance.quantum import CardinalityProblem, CardinalityQAOAPlan
from openqml.interop.unified_executor import UnifiedExecutionSession
from openqml.qml.generative import MPSBornMachine
from openqml.sim import MPSBackend, _rust


def _connected(width):
    circuit = oq.Circuit(width).ry(0.8, 0)
    for q in range(width - 1):
        circuit = circuit.cx(q, q + 1)
    # The trailing rotations prevent reducing the entangling layer to classical
    # permutations. Some output bits must be measured from the MPS itself.
    for q in range(width):
        circuit = circuit.ry(0.31 + 0.1 * q / width, q)
    return circuit


@pytest.mark.parametrize("backend", ["mps", "numpy"])
def test_connected_terminal_mps_counts_and_projection(backend):
    width = 41
    circuit = _connected(width)
    result = oq.execute(circuit, shots=3000, seed=7, max_memory_mb=8, backend=backend)
    assert result.backend == "mps"
    assert result.statevector is None and result.probabilities is None
    assert sum(result.counts.values()) == 3000
    assert all(len(bits) == width for bits in result.counts)
    readout = oq.SparsePauliString(width, {0: "Z", width - 1: "Z"})
    exact = oq.expectation(circuit, readout, backend="mps", max_memory_mb=8)
    empirical = (
        sum((1 if bits[0] == bits[-1] else -1) * n for bits, n in result.counts.items()) / 3000
    )
    assert empirical == pytest.approx(exact, abs=0.06)
    measured = circuit.measure(0, 7).measure(width - 1, 3).measure(12, 7)
    counts = oq.sample(
        measured, shots=3000, seed=7, backend=backend, classical_bits=(7, 3), max_memory_mb=8
    )
    direct = oq.sample(
        circuit, shots=3000, seed=7, backend=backend, qubits=(12, width - 1), max_memory_mb=8
    )
    # Last write wins. Both requests have the same causal cone.
    assert counts == direct


def test_mps_sampling_respects_route_and_budget():
    c = oq.Circuit(6).ry(0.62, 5).cx(5, 0).ry(0.4, 0).cx(0, 3).ry(-0.6, 3).h(1)
    c = c.swap(1, 4).ry(0.27, 4)
    result = oq.sample(c, shots=20000, backend=MPSBackend(layout="auto"), seed=19)
    prob = np.abs(oq.statevector(c)) ** 2
    empirical = np.asarray([result.get(format(i, "06b"), 0) / 20000 for i in range(64)])
    np.testing.assert_allclose(empirical, prob, atol=0.012)
    with pytest.raises(oq.ResourceError):
        oq.sample(c, backend=MPSBackend(max_bond_dimension=1), shots=10)
    with pytest.raises(oq.ValidationError):
        oq.sample(c.measure(0, 0).x(0), backend="mps", shots=10)


def test_interop_sparse_observable_and_sampler_preserve_order():
    width = 45
    circuit = _connected(width)
    session = UnifiedExecutionSession(
        backend="mps", output_order="little", observable_order="little"
    )
    raw = oq.sample(circuit, shots=1000, seed=8, backend="mps")
    result = session.execute(circuit, mode="sampler", shots=1000, seed=8)
    assert result.metadata["backend"] == "mps"
    assert result.probabilities is None and result.counts == {k[::-1]: v for k, v in raw.items()}
    obs = oq.SparsePauliString(width, {0: "Z"}, 0.8)
    reference = oq.expectation(
        circuit, oq.SparsePauliString(width, {width - 1: "Z"}, 0.8), backend="mps"
    )
    exact = session.execute(circuit, mode="estimator", observable=obs)
    shot = session.execute(circuit, mode="estimator", observable=obs, shots=10000, seed=32)
    assert exact.expectation == pytest.approx(reference)
    assert shot.expectation == pytest.approx(reference, abs=0.025)


def test_born_machine_uses_shared_sampler_and_memory_budget():
    model = MPSBornMachine(65, bond_dim=3, seed=19)
    a = model.sample(400, seed=23, backend="numpy")
    b = model.sample(400, seed=23, backend="auto", workers=4)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.int8 and a.shape == (400, 65)
    with pytest.raises(oq.ResourceError):
        model.sample(10**6, max_memory_mb=1)


def test_finance_rewind_energy_gradient_and_wide_mps_sampling():
    n = 5
    rng = np.random.default_rng(51)
    problem = CardinalityProblem(
        matrix=np.diag(rng.uniform(0.03, 0.06, n)), linear=-rng.uniform(0.01, 0.1, n), cardinality=2
    )
    plan = CardinalityQAOAPlan(problem, depth=1, topology="line", counterdiabatic="none")
    w = plan.initial_parameters()
    reference = plan.expectation(w, backend="numpy")
    value, gradient = plan.value_and_gradient(w)
    assert value == pytest.approx(reference, abs=1e-11)
    np.testing.assert_allclose(
        plan.expectation(np.stack((w, w + 0.1)), backend="pauli-rewind"),
        plan.expectation(np.stack((w, w + 0.1)), backend="numpy"),
        atol=1e-11,
    )
    for j in range(len(w)):
        d = np.eye(len(w))[j] * 1e-5
        fd = (plan.expectation(w + d) - plan.expectation(w - d)) / 2e-5
        assert gradient[j] == pytest.approx(fd, abs=1e-8)
    n = 36
    problem = CardinalityProblem(
        matrix=np.eye(n) * 0.05, linear=np.linspace(-0.1, -0.02, n), cardinality=3, max_memory_mb=16
    )
    wide = CardinalityQAOAPlan(problem, depth=1, topology="line", counterdiabatic="none")
    sample = wide.sample(wide.initial_parameters(), shots=512, backend="mps", seed=38)
    assert sample.feasible_shots == 512 and sample.invalid_shots == 0
    assert sample.selection.sum() == 3


def test_qaoa_dispatch_and_user_selected_backend():
    problem = CardinalityProblem(np.eye(4), np.arange(4.0), 2)
    plan = CardinalityQAOAPlan(problem, depth=1, topology="line", counterdiabatic="none")
    weights = plan.initial_parameters()
    rows = np.stack([weights, weights + 0.1])
    ref = plan.expectation(rows, backend="numpy")
    np.testing.assert_allclose(plan.expectation(rows), ref, atol=1e-12)
    np.testing.assert_allclose(plan.expectation(rows, backend=MPSBackend()), ref, atol=1e-12)
    np.testing.assert_allclose(
        plan.expectation(rows, backend="numpy", dense_qubit_limit=1), ref, atol=1e-12
    )
    assert plan.expectation(np.empty((0, len(weights))), backend="pauli-rewind").shape == (0,)
    with pytest.raises(oq.ResourceError):
        plan.expectation(weights, backend="router", max_memory_mb=1e-6)


def test_torch_rewind_joint_input_and_weight_gradient():
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumLayer

    n = 1089
    c = oq.Circuit(n).ry(oq.Parameter("x"), n - 1).rx(oq.Parameter("w"), n - 1)
    readouts = [oq.SparsePauliString(n, {n - 1: axis}) for axis in ("Z", "X")]
    layer = QuantumLayer(
        c,
        ("x",),
        ("w",),
        readouts,
        gradient_method="pauli-rewind",
        dtype=torch.float64,
        device="cpu",
    )
    x = torch.tensor([[0.2], [0.5]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    y = layer.functional(w, x)
    y.sum().backward()
    expected = torch.cat((torch.cos(x) * torch.cos(w), torch.sin(x)), dim=1)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(x.grad, -torch.sin(x) * torch.cos(w) + torch.cos(x))
    torch.testing.assert_close(w.grad, -(torch.cos(x) * torch.sin(w)).sum().reshape(1))
    _, tang = torch.func.jvp(
        lambda a, b: layer.functional(a, b), (w, x), (torch.ones_like(w), torch.ones_like(x))
    )
    torch.testing.assert_close(tang, torch.cat((-torch.sin(x + w), torch.cos(x)), dim=1))
    if _rust.rewind_kernel() is not None:
        assert layer.adjoint_plan.backend == "rust"


def test_jax_rewind_jit_and_transpose():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from openqml.qml.interfaces.jax import QuantumLayer

    n = 1025
    c = oq.Circuit(n).ry(oq.Parameter("x"), n - 1).rx(oq.Parameter("w"), n - 1)
    layer = QuantumLayer(
        c, ("x",), ("w",), [oq.SparsePauliString(n, {n - 1: "Z"})], gradient_method="pauli-rewind"
    )
    x, w = jnp.array([[0.2], [0.5]]), jnp.array([0.3])
    value, gradient = jax.jit(jax.value_and_grad(lambda a: layer(a, x).sum()))(w)
    np.testing.assert_allclose(value, np.sum(np.cos(x) * np.cos(w)), atol=2e-7)
    np.testing.assert_allclose(gradient, -np.sum(np.cos(x) * np.sin(w)).reshape(1), atol=2e-7)


def test_flax_rewind_training():
    pytest.importorskip("flax")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from openqml.qml.interfaces.flax import QuantumLayer

    n = 1025
    c = oq.Circuit(n).ry(oq.Parameter("x"), n - 1).rx(oq.Parameter("w"), n - 1)
    layer = QuantumLayer(
        c,
        ("x",),
        ("w",),
        (oq.SparsePauliString(n, {n - 1: "Z"}),),
        gradient_method="pauli-rewind",
    )
    x = jnp.array([[0.2], [0.5]])
    params = layer.init(jax.random.PRNGKey(4), x)
    value, grad = jax.jit(jax.value_and_grad(lambda p: layer.apply(p, x).sum()))(params)
    w = params["params"]["weights"]
    np.testing.assert_allclose(value, np.sum(np.cos(x) * np.cos(w)), atol=3e-7)
    np.testing.assert_allclose(
        grad["params"]["weights"], -np.sum(np.cos(x) * np.sin(w)).reshape(1), atol=3e-7
    )
