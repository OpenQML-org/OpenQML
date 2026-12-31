"""Native state geometry matches an independent CPU adjoint metric and derivatives."""

import numpy as np
import pytest

import openqml as oq
from tests import as_numpy
from tests._comparison import arrays_close, arrays_equal, tensors_close


def _plan():
    a, b, phase = (oq.Parameter(n) for n in ("a", "b", "phase"))
    circuit = oq.Circuit(6).ry(a * b, 0).rz(a.sin(), 0).ry(b, 5).with_global_phase(phase)
    return oq.quantum_metric(circuit, parameters=("a", "b", "phase"))


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_metric_factorization_phase_nullspace_and_parameter_derivatives(backend):
    lib = pytest.importorskip(backend)
    xp = lib if backend == "torch" else lib.numpy
    plan = _plan()
    reference = plan.matrix({"a": 0.3, "b": 0.4, "phase": 0.7})
    theta = xp.asarray([0.3, 0.4, 0.7], dtype=xp.float64 if backend == "torch" else xp.float32)
    vector = xp.asarray([0.2, -0.4, 0.8], dtype=theta.dtype)

    def function(value):
        return plan.native_matvec(
            dict(zip(plan.parameters, value, strict=True)), vector, backend=backend
        )

    actual = function(theta)
    if not arrays_close(as_numpy(actual), reference @ as_numpy(vector), rtol=3e-5, atol=2e-7):
        pytest.fail("Numerical results differ.")
    if not (abs(float(actual[-1])) < 2e-7):
        pytest.fail("Unexpected result.")
    if backend == "torch":
        theta.requires_grad_()
        derivative = lib.autograd.grad(function(theta).sum(), theta)[0]
        if actual.device != theta.device:
            pytest.fail("Unexpected result.")
    else:
        derivative = lib.jit(lib.grad(lambda x: function(x).sum()))(theta)
        if not arrays_close(lib.jit(function)(theta), actual, rtol=3e-5, atol=2e-7):
            pytest.fail("Numerical results differ.")
    h = 1e-5
    expected = []
    for i in range(3):
        plus, minus = np.array([0.3, 0.4, 0.7]), np.array([0.3, 0.4, 0.7])
        plus[i] += h
        minus[i] -= h
        matrices = [plan.matrix(dict(zip(plan.parameters, x, strict=True))) for x in (plus, minus)]
        expected.append(
            (((matrices[0] - matrices[1]) / (2 * h)) @ np.array([0.2, -0.4, 0.8])).sum()
        )
    if not arrays_close(as_numpy(derivative), expected, atol=2e-6, rtol=3e-4):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("rank", [0, 2])
def test_native_cg_certifies_the_actual_system_and_preserves_native_results(backend, rank):
    lib = pytest.importorskip(backend)
    xp = lib if backend == "torch" else lib.numpy
    plan, bindings = _plan(), {"a": 0.3, "b": 0.4, "phase": 0.7}
    gradient = xp.asarray([0.2, -0.4, 0.8], dtype=xp.float64 if backend == "torch" else xp.float32)

    def run(value):
        return plan.native_natural_gradient(
            bindings,
            value,
            backend=backend,
            damping=0.05,
            max_iterations=8,
            tolerance=1e-5,
            preconditioner_rank=rank,
        )

    result = run(gradient) if backend == "torch" else lib.jit(run)(gradient)
    matrix = plan.matrix(bindings) + 0.05 * np.eye(3)
    expected = np.linalg.solve(matrix, as_numpy(gradient))
    if not (bool(result.converged)):
        pytest.fail("Unexpected result.")
    if not arrays_close(as_numpy(result.direction), expected, rtol=3e-5, atol=3e-6):
        pytest.fail("Numerical results differ.")
    residual = np.linalg.norm(matrix @ as_numpy(result.direction) - as_numpy(gradient))
    if not (residual < 1e-5):
        pytest.fail("Unexpected result.")
    if not (float(result.residual_norm) < 1e-5):
        pytest.fail("Unexpected result.")
    if not (int(result.metric_products) >= int(result.iterations) + 1 + rank):
        pytest.fail("Unexpected result.")
    if rank:
        if backend == "torch":
            g = gradient.detach().requires_grad_()
            derivative = lib.autograd.grad(run(g).direction.sum(), g)[0]
        else:
            derivative = lib.jit(lib.grad(lambda g: run(g).direction.sum()))(gradient)
        if not arrays_close(
            as_numpy(derivative), np.linalg.solve(matrix, np.ones(3)), atol=3e-4, rtol=3e-4
        ):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_spectral_step_preserves_inactive_subspaces_and_certifies_only_the_original_solve(backend):
    lib = pytest.importorskip(backend)
    xp = lib if backend == "torch" else lib.numpy
    parameters = tuple(oq.Parameter(f"p{i}") for i in range(4))
    circuit = oq.Circuit(4)
    for i, parameter in enumerate(parameters):
        circuit = circuit.ry(parameter, i)
    plan = oq.quantum_metric(circuit)
    bindings = {name: 0.2 for name in plan.parameters}
    gradient = xp.asarray([1.0, 0, 0, 0], dtype=xp.float64 if backend == "torch" else xp.float32)
    result = plan.spectral_step(
        bindings,
        gradient,
        block_shapes=((2, 2),),
        backend=backend,
        mixing=1,
        max_step_norm=0.02,
        learning_rate=1,
        damping=0.05,
    )
    if not arrays_close(as_numpy(result.step), [0.02, 0, 0, 0], atol=2e-7):
        pytest.fail("Numerical results differ.")
    if not (bool(result.natural.converged) and float(result.alignment) > 0):
        pytest.fail("Unexpected result.")
    if bool(result.used_natural_direction):
        pytest.fail("Unexpected result.")
    if not arrays_close(
        (plan.matrix(bindings) + 0.05 * np.eye(4)) @ as_numpy(result.natural.direction),
        [1, 0, 0, 0],
        atol=3e-6,
    ):
        pytest.fail("Numerical results differ.")
    zero = plan.spectral_step(bindings, gradient * 0, block_shapes=((2, 2),), backend=backend)
    if not arrays_equal(as_numpy(zero.step), np.zeros(4)):
        pytest.fail("Numerical results differ.")
    if not (bool(zero.natural.converged)):
        pytest.fail("Unexpected result.")


def test_native_geometry_keeps_higher_torch_derivatives_and_fullgraph_capture():
    torch = pytest.importorskip("torch")
    plan = _plan()
    theta = torch.tensor([0.3, 0.4, 0.7], dtype=torch.float64, requires_grad=True)
    vector = torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64)

    def f(value):
        return plan.native_matvec(dict(zip(plan.parameters, value, strict=True)), vector)

    if not (torch.autograd.gradcheck(f, (theta,))):
        pytest.fail("Unexpected result.")
    if not (torch.autograd.gradgradcheck(f, (theta,))):
        pytest.fail("Unexpected result.")
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) >= (2, 4):
        compiled = oq.compile_compute(f, backend="torch", compiler="eager", fullgraph=True)
        if not tensors_close(compiled(theta), f(theta)):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_sample_geometry_is_the_weighted_mean_without_per_sample_metric_matrices(backend):
    lib = pytest.importorskip(backend)
    xp = lib if backend == "torch" else lib.numpy
    plan = _plan()
    dtype = xp.float64 if backend == "torch" else xp.float32
    a = xp.asarray([0.1, 0.3, -0.2], dtype=dtype)
    b = xp.asarray(0.4, dtype=dtype)
    mass = xp.asarray([0.2, 0.3, 0.5], dtype=dtype)
    vector = xp.asarray([0.2, -0.4, 0.8], dtype=dtype)

    def run(weights):
        return plan.native_matvec(
            {"a": a, "b": b, "phase": 0.7}, vector, sample_weights=weights, backend=backend
        )

    matrices = [plan.matrix({"a": value, "b": 0.4, "phase": 0.7}) for value in (0.1, 0.3, -0.2)]
    expected = sum(p * matrix for p, matrix in zip((0.2, 0.3, 0.5), matrices, strict=True))
    result = run(mass) if backend == "torch" else lib.jit(run)(mass)
    if not arrays_close(
        as_numpy(result), expected @ np.array([0.2, -0.4, 0.8]), rtol=3e-5, atol=2e-7
    ):
        pytest.fail("Numerical results differ.")
    if backend == "torch":
        mass.requires_grad_()
        derivative = lib.autograd.grad(run(mass).sum(), mass)[0]
        if not (lib.isfinite(derivative).all() and bool(derivative.abs().sum() > 0)):
            pytest.fail("Unexpected result.")
    else:
        derivative = lib.jit(lib.grad(lambda weights: run(weights).sum()))(mass)
        if not (np.isfinite(derivative).all() and np.abs(derivative).sum() > 0):
            pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        run(mass * 0)


def test_native_geometry_admits_work_before_state_allocation_and_validates_bindings():
    torch = pytest.importorskip("torch")
    x = oq.Parameter("x")
    circuit = oq.Circuit(5).h(0)
    for i in range(4):
        circuit = circuit.cx(i, i + 1)
    for _ in range(20):
        circuit = circuit.ry(x, 0)
    plan = oq.quantum_metric(circuit)
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=0.001)):
        with pytest.raises(oq.ResourceError):
            plan.native_matvec({"x": 0.2}, torch.ones(1, dtype=torch.float64))
    plan = _plan()
    for bindings, vector in (
        ({}, torch.ones(3)),
        ({"a": 0.2, "b": 0.3, "phase": 0.1}, torch.ones(2)),
    ):
        with pytest.raises(oq.ValidationError):
            plan.native_matvec(bindings, vector)


def test_native_geometry_runs_on_a_physical_cuda_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A physical CUDA device is required.")
    plan = _plan()
    vector = torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64, device="cuda")
    result = plan.native_natural_gradient(
        {"a": 0.3, "b": 0.4, "phase": 0.7}, vector, damping=0.05, max_iterations=8
    )
    if not (result.direction.is_cuda and result.residual_norm.is_cuda):
        pytest.fail("Unexpected result.")
    if not (bool(result.converged)):
        pytest.fail("Unexpected result.")


def test_quantum_metric_plan_matrix_matches_matvec():
    from openqml import Circuit, Parameter
    from openqml.autodiff.geometry import QuantumMetricPlan

    c = Circuit(4)
    ps = [Parameter(f"p{i}") for i in range(6)]
    for i in range(4):
        c = c.ry(ps[i], i)
    c = c.cx(0, 1).cx(2, 3).rz(ps[4], 0).rx(ps[5], 2)
    gmp = QuantumMetricPlan(c)
    b = {f"p{i}": 0.2 + 0.1 * i for i in range(6)}
    mat = gmp.matrix(b)
    for j in range(6):
        ej = np.zeros(6)
        ej[j] = 1.0
        np.testing.assert_allclose(mat[:, j], gmp.matvec(b, ej), atol=1e-12)


def test_quantum_metric_plan_matrix_shared_param_memory_fallback():
    from openqml import Circuit, Parameter
    from openqml.autodiff.geometry import QuantumMetricPlan

    t0, t1, t2 = Parameter("t0"), Parameter("t1"), Parameter("t2")
    c = Circuit(10).ry(t0, 0).rx(t1, 1)
    for q in range(7):
        c = c.cx(q, q + 1)
    c = c.ry(t0, 8).rz(t2, 9).cx(8, 9)
    binds = {"t0": 0.4, "t1": -0.6, "t2": 0.9}
    m_full = QuantumMetricPlan(c).matrix(binds)
    m_low = QuantumMetricPlan(c, max_memory_mb=0.072).matrix(binds)
    np.testing.assert_allclose(m_low, m_full, atol=1e-12)


def test_dense_qgt_routing_uses_memory_and_work_not_parameter_ceiling():
    from types import SimpleNamespace

    from openqml.autodiff.native_geometry import _can_assemble_dense_qgt

    count = 600
    circuit = SimpleNamespace(
        num_qubits=8,
        operations=(SimpleNamespace(name="ry", qubits=(0,)),) * 6000,
    )
    plan = SimpleNamespace(
        parameters=tuple(range(count)),
        _plans=((SimpleNamespace(circuit=circuit), tuple(range(count))),),
        max_memory_mb=128,
    )
    assert _can_assemble_dense_qgt(plan, iterations=600)
    assert not _can_assemble_dense_qgt(plan, iterations=1)
    plan.max_memory_mb = 1
    assert not _can_assemble_dense_qgt(plan, iterations=600)
