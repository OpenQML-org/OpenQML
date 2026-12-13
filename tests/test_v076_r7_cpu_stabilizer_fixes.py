"""Regression tests for Round-7 CPU Simulator, Stabilizer, Density, Pauli & Compute Kernel fixes."""

from __future__ import annotations

import numpy as np
import pytest

import openqml as oq
from openqml.compute.kernel import ComputeKernel
from openqml.errors import ValidationError
from openqml.runtime.backends import ExecutionOptions
from openqml.sim._stabilizer import sample_counts
from openqml.sim.execution import ExpectationPlan
from openqml.sim.sparse_pauli import walsh_pauli_z_decompose

# ---------------------------------------------------------------------------
# Defect 1: ComputeKernel.factorized_solve 2D matrix RHS on JAX/NumPy/Torch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize(
    ("a_shape", "b_shape"),
    [
        ((4, 4, 4), (4, 4)),  # B == N
        ((2, 4, 4), (4, 4)),  # B != N
        ((4, 4, 4), (4,)),  # batched 1D RHS
        ((4, 4), (2, 4, 3)),  # unbatched A, batched 2D RHS
    ],
)
def test_factorized_solve_matches_solve_2d_rhs_across_backends(backend, a_shape, b_shape):
    rng = np.random.default_rng(42)
    a_np = rng.normal(size=a_shape) + 4.0 * np.eye(4)
    b_np = rng.normal(size=b_shape)

    if backend == "torch":
        torch = pytest.importorskip("torch")
        a = torch.as_tensor(a_np, dtype=torch.float64)
        b = torch.as_tensor(b_np, dtype=torch.float64)
    elif backend == "jax":
        jnp = pytest.importorskip("jax.numpy")
        a = jnp.asarray(a_np)
        b = jnp.asarray(b_np)
    else:
        a, b = a_np, b_np

    kernel = ComputeKernel()
    expected = kernel.solve(a, b)
    actual = kernel.factorized_solve(a)(b)

    assert tuple(actual.shape) == tuple(expected.shape)
    if backend in {"numpy", "jax"} and b_shape == (4, 4):
        assert tuple(actual.shape) == a_shape[:-2] + (4, 4)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Defect 2: ComputeKernel.solve, factorized_solve, svd on integer Torch tensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["int64", "int32", "int16", "uint8"])
def test_compute_kernel_linalg_on_integer_torch_tensors(dtype_name):
    torch = pytest.importorskip("torch")
    jnp = pytest.importorskip("jax.numpy")

    a_np = np.array([[4, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=np.int64)
    b_np = np.array([1, 2, 3], dtype=np.int64)

    dtype = getattr(torch, dtype_name)
    a_t = torch.tensor(a_np, dtype=dtype)
    b_t = torch.tensor(b_np, dtype=dtype)

    kernel = ComputeKernel()
    ref_solve = kernel.solve(a_np, b_np)
    ref_u, ref_s, ref_vh = kernel.svd(a_np)
    jax_solve = kernel.solve(jnp.asarray(a_np), jnp.asarray(b_np))

    sol_t = kernel.solve(a_t, b_t)
    fac_t = kernel.factorized_solve(a_t)(b_t)
    u_t, s_t, vh_t = kernel.svd(a_t)

    assert sol_t.dtype == torch.float64
    assert fac_t.dtype == torch.float64
    assert s_t.dtype == torch.float64

    np.testing.assert_allclose(sol_t.numpy(), ref_solve, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fac_t.numpy(), ref_solve, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sol_t.numpy(), np.asarray(jax_solve), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_t.numpy(), ref_s, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose((u_t * s_t) @ vh_t, a_np.astype(np.float64), rtol=1e-10, atol=1e-10)


def test_compute_kernel_solve_mixed_float_and_int_torch():
    torch = pytest.importorskip("torch")
    a_np = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float32)
    b_np = np.array([1, 2], dtype=np.int64)

    kernel = ComputeKernel()
    sol = kernel.solve(torch.tensor(a_np), torch.tensor(b_np))
    ref = kernel.solve(a_np, b_np)
    np.testing.assert_allclose(sol.numpy(), ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Defect 3: density_matrix non-finite inactive/phase parameters on Torch/JAX
# ---------------------------------------------------------------------------


def _make_inactive_branch_circuit():
    theta = oq.Parameter("theta")
    unused = oq.Parameter("unused")
    c = oq.Circuit(1).ry(theta, 0).classical_set(0, 0)
    c = c.if_else(oq.ClassicalCondition((0,), 1), oq.Circuit(1).rx(unused, 0), oq.Circuit(1))
    return c


def _make_global_phase_circuit():
    theta = oq.Parameter("theta")
    phi = oq.Parameter("phi")
    return oq.Circuit(1).ry(theta, 0).with_global_phase(phi)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["inactive_branch", "global_phase"])
def test_density_matrix_rejects_nonfinite_inactive_or_phase_params(backend, bad_value, kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def wrap(v):
            return torch.tensor(v, dtype=torch.float64)
    elif backend == "jax":
        jnp = pytest.importorskip("jax.numpy")

        def wrap(v):
            return jnp.asarray(v, dtype=jnp.float32)
    else:

        def wrap(v):
            return np.asarray(v, dtype=np.float64)

    if kind == "inactive_branch":
        circuit = _make_inactive_branch_circuit()
        bindings = {"theta": wrap(0.4), "unused": wrap(bad_value)}
    else:
        circuit = _make_global_phase_circuit()
        bindings = {"theta": wrap(0.4), "phi": wrap(bad_value)}

    with pytest.raises(ValidationError):
        oq.density_matrix(circuit, bindings, backend=backend)


def test_density_matrix_autograd_torch_and_jax_jit():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    for circuit, extra_name in [
        (_make_inactive_branch_circuit(), "unused"),
        (_make_global_phase_circuit(), "phi"),
    ]:
        # Torch autograd
        theta_t = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        extra_t = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        rho_t = oq.density_matrix(circuit, {"theta": theta_t, extra_name: extra_t}, backend="torch")
        loss_t = rho_t[0, 0].real
        g_theta, g_extra = torch.autograd.grad(loss_t, (theta_t, extra_t))
        assert np.isfinite(float(g_theta))
        np.testing.assert_allclose(float(g_theta), -0.5 * np.sin(0.5), rtol=1e-6, atol=1e-6)
        assert float(g_extra) == 0.0

        # JAX grad + jit
        def fn(th, ex, circuit=circuit, extra_name=extra_name):
            rho = oq.density_matrix(circuit, {"theta": th, extra_name: ex}, backend="jax")
            return jnp.real(rho[0, 0])

        jitted_val = jax.jit(fn)
        jitted_grad = jax.jit(jax.grad(fn, argnums=(0, 1)))

        val = jitted_val(jnp.asarray(0.5), jnp.asarray(0.7))
        np.testing.assert_allclose(float(val), np.cos(0.25) ** 2, rtol=1e-5, atol=1e-5)

        jg_theta, jg_extra = jitted_grad(jnp.asarray(0.5), jnp.asarray(0.7))
        np.testing.assert_allclose(float(jg_theta), -0.5 * np.sin(0.5), rtol=1e-5, atol=1e-5)
        assert float(jg_extra) == 0.0

        # Under jax.jit, non-finite inactive param stays JIT-compatible and marks output NaN
        bad_val = jitted_val(jnp.asarray(0.5), jnp.asarray(float("nan")))
        assert np.isnan(float(bad_val))


# ---------------------------------------------------------------------------
# Defect 4: ExpectationPlan.evaluate inactive parameter validation & zero-grad
# ---------------------------------------------------------------------------


def _make_plan_with_inactive_param() -> ExpectationPlan:
    theta = oq.Parameter("theta")
    unused = oq.Parameter("unused")
    # Qubit 1 is outside the lightcone of Z0/X0, so `unused` is eliminated as inactive.
    c = oq.Circuit(2).ry(theta, 0).rx(unused, 1)
    plan = ExpectationPlan(c, [oq.PauliString("ZI"), oq.PauliString("XI")])
    assert isinstance(plan, ExpectationPlan)
    assert "theta" in plan.active_parameters
    assert "unused" not in plan.active_parameters
    return plan


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_expectation_plan_rejects_nonfinite_inactive_params(backend, batched, bad_value):
    plan = _make_plan_with_inactive_param()
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def mk(v):
            return torch.tensor(v, dtype=torch.float64)
    elif backend == "jax":
        jnp = pytest.importorskip("jax.numpy")

        def mk(v):
            return jnp.asarray(v, dtype=jnp.float32)
    else:

        def mk(v):
            return np.asarray(v, dtype=np.float64)

    if batched:
        bindings = {"theta": mk([0.2, 0.5]), "unused": mk([0.1, bad_value])}
    else:
        bindings = {"theta": mk(0.3), "unused": mk(bad_value)}

    with pytest.raises(ValidationError):
        plan.evaluate(bindings, backend=backend)


@pytest.mark.parametrize("batched", [False, True])
def test_expectation_plan_zero_grad_for_inactive_params_torch_and_jax(batched):
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    plan = _make_plan_with_inactive_param()

    if batched:
        th_vals = [0.3, 0.7]
        un_vals = [1.1, 2.2]
    else:
        th_vals = 0.3
        un_vals = 1.1

    # Torch autograd (must not raise RuntimeError for unused parameter)
    th_t = torch.tensor(th_vals, dtype=torch.float64, requires_grad=True)
    un_t = torch.tensor(un_vals, dtype=torch.float64, requires_grad=True)
    out_t = plan.evaluate({"theta": th_t, "unused": un_t}, backend="torch")
    expected_shape = (2, 2) if batched else (2,)
    assert tuple(out_t.shape) == expected_shape

    g_th, g_un = torch.autograd.grad(out_t[..., 0].sum(), (th_t, un_t))
    np.testing.assert_allclose(g_th.numpy(), -np.sin(th_vals), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(g_un.numpy(), np.zeros_like(un_vals, dtype=np.float64))

    # JAX grad + jit
    def fn(th, un):
        return plan.evaluate({"theta": th, "unused": un}, backend="jax")[..., 0].sum()

    jg_th, jg_un = jax.jit(jax.grad(fn, argnums=(0, 1)))(
        jnp.asarray(th_vals, dtype=jnp.float32),
        jnp.asarray(un_vals, dtype=jnp.float32),
    )
    np.testing.assert_allclose(np.asarray(jg_th), -np.sin(th_vals), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(jg_un), np.zeros_like(un_vals, dtype=np.float32))


# ---------------------------------------------------------------------------
# Defect 5: walsh_pauli_z_decompose reconstruction_error uses filtered spectrum
# ---------------------------------------------------------------------------


def test_walsh_pauli_z_decompose_reconstruction_error_from_filtered_spectrum():
    diag = np.arange(1.0, 9.0, dtype=np.float64)

    exact = walsh_pauli_z_decompose(diag, tol=1e-12)
    assert exact["reconstruction_error"] < 1e-12
    assert exact["num_terms"] == 4

    truncated = walsh_pauli_z_decompose(diag, tol=1.5)
    assert truncated["reconstruction_error"] == pytest.approx(1.5, abs=1e-12)
    assert truncated["num_terms"] == 2

    dropped_all = walsh_pauli_z_decompose(diag, tol=10.0)
    assert dropped_all["terms"] == []
    assert dropped_all["num_terms"] == 0
    assert dropped_all["reconstruction_error"] == pytest.approx(8.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 6: _stabilizer.sample_counts validates classical_bits on unmeasured circuits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [(0,), (1, 0), ()])
def test_stabilizer_sample_counts_rejects_classical_bits_on_unmeasured_circuit(bits):
    circuit = oq.Circuit(2).x(0).h(1)
    options = ExecutionOptions(seed=7)
    with pytest.raises(ValidationError):
        sample_counts(circuit, 16, options, bits)


def test_stabilizer_sample_counts_valid_unmeasured_and_measured():
    options = ExecutionOptions(seed=7)

    # Unmeasured with classical_bits=None works
    unmeasured = oq.Circuit(2).x(0)
    assert sample_counts(unmeasured, 10, options, None) == {"10": 10}

    # Measured with valid classical_bits works
    measured = oq.Circuit(2).x(0).measure(0, 2).measure(1, 0)
    assert sample_counts(measured, 10, options, (2, 0)) == {"10": 10}
    assert sample_counts(measured, 10, options, ()) == {"": 10}

    # Measured with out-of-range or duplicate classical_bits raises ValidationError
    with pytest.raises(ValidationError):
        sample_counts(measured, 10, options, (3,))
    with pytest.raises(ValidationError):
        sample_counts(measured, 10, options, (0, 0))


def test_native_sampling_admits_flat_circuits_without_spending_a_decomposition_budget():
    from openqml.errors import ConversionError
    from openqml.ir.compiler import decompose

    gate = oq.Circuit(2).x(1).operations[0]
    circuit = oq.Circuit(2, (gate,) * 100_001)
    assert oq.sample(circuit, 12, seed=17, max_memory_mb=1) == {"01": 12}
    with pytest.raises(oq.ResourceError):
        oq.sample(circuit, 12, max_qubits=1)
    with pytest.raises(ConversionError, match="max_operations"):
        decompose(circuit, max_operations=100)


def test_wide_clifford_sampling_fits_a_linear_workspace():
    n = 8193
    builder = oq.CircuitBuilder(n).h(0)
    for q in range(1, n):
        builder.cx(q - 1, q)
    options = ExecutionOptions(seed=11, max_memory_mb=0.25)
    counts = sample_counts(builder.build(), 1_000_000, options, None)
    assert set(counts) == {"0" * n, "1" * n}
    assert sum(counts.values()) == 1_000_000
    assert abs(counts["0" * n] - 500_000) < 4000

    pairs = 513
    builder = oq.CircuitBuilder(2 * pairs)
    for q in range(pairs):
        builder.h(q).cy(q, q + pairs).cz(q, q + pairs)
    circuit = builder.build()
    counts = sample_counts(circuit, 131, options, None)
    assert sum(counts.values()) == 131
    assert all(bits[:pairs] == bits[pairs:] for bits in counts)
    assert counts == sample_counts(circuit, 131, options, None)
    with pytest.raises(oq.ResourceError):
        sample_counts(circuit, 131, ExecutionOptions(seed=11, max_memory_mb=0.04), None)


def test_clifford_branch_sampling_respects_phases_and_measurement_overwrites():
    circuit = oq.Circuit(5).x(0).sx(0).sxdg(1).cy(0, 2).iswap(1, 3).cx(2, 3).y(4)
    support = {format(i, "05b") for i, a in enumerate(oq.statevector(circuit)) if abs(a) > 1e-10}
    options = ExecutionOptions(seed=8)
    counts = sample_counts(circuit, 8192, options, None)
    assert set(counts) == support
    assert all(abs(value - 8192 / len(support)) < 250 for value in counts.values())
    measured = circuit.measure(0, 2).measure(4, 2).measure(2, 3).measure(2, 0)
    assert set(sample_counts(measured, 256, options, None)) == {"0010", "1011"}

    interfering = oq.Circuit(2).h(0).swap(0, 1).z(1).h(1)
    assert sample_counts(interfering, 81, options, None) == {"01": 81}
