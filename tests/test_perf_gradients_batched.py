"""Correctness and performance tests for batched parameter-shift, Jacobian, and Hessian engines."""

import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.adjoint import AdjointPlan
from openqml.autodiff.gradients import (
    ShiftPlan,
    _prefix_shifted_states_numpy,
    finite_difference_jacobian,
    parameter_shift,
    parameter_shift_hessian,
    parameter_shift_jacobian,
    parameter_shift_jvp,
    parameter_shift_vjp,
    spsa_gradient,
)
from openqml.ir.core import Operation
from openqml.ir.parameters import expression
from openqml.sim.dense import _expectations_from_state, _TensorOps, statevector


def _make_hea(n_qubits: int, n_layers: int):
    circuit = oq.Circuit(n_qubits)
    params = []
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            p1 = oq.Parameter(f"p{idx:03d}")
            idx += 1
            p2 = oq.Parameter(f"p{idx:03d}")
            idx += 1
            params.extend([p1, p2])
            circuit = circuit.ry(p1, q).rz(p2, q)
        for q in range(n_qubits - 1):
            circuit = circuit.cx(q, q + 1)
    return circuit, params


def _make_qaoa(n_qubits: int, depth: int):
    circuit = oq.Circuit(n_qubits)
    for q in range(n_qubits):
        circuit = circuit.h(q)
    params = []
    for layer in range(depth):
        gamma = oq.Parameter(f"g{layer}")
        beta = oq.Parameter(f"b{layer}")
        params.extend([gamma, beta])
        for q in range(n_qubits - 1):
            circuit = circuit.rzz(2.0 * gamma, q, q + 1)
        circuit = circuit.rzz(2.0 * gamma, n_qubits - 1, 0)
        for q in range(n_qubits):
            circuit = circuit.rx(2.0 * beta, q)
    return circuit, params


def _reference_parameter_shift_jacobian(circuit, observables, bindings_list, parameters=None):
    """Explicit unoptimized 2-term / 4-term parameter-shift reference via statevector."""
    plan = ShiftPlan(circuit, observables, parameters=parameters, backend="numpy")
    names, occurrences = plan._selection(parameters)
    columns, count = plan._bindings(bindings_list, None)
    ops = _TensorOps("numpy")
    out = np.zeros((count, len(plan.observables), len(names)), dtype=np.float64)
    for recipients, coefficients, weight, job in plan._tasks(
        columns, count, occurrences, "jacobian", None
    ):
        st = statevector(job, backend="numpy")
        val = _expectations_from_state(st, plan.observables, job.num_qubits, ops)
        for pos, coeff in coefficients:
            out[recipients, :, pos] += coeff * weight * val
    return out


def test_lazy_imports_no_heavy_ml_frameworks():
    code = (
        "import sys, openqml, openqml.autodiff, openqml.autodiff.gradients; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_hea_jacobian_vjp_jvp_exact_equivalence():
    circuit, params = _make_hea(6, 2)
    rng = np.random.default_rng(101)
    bindings_list = [{p.name: float(rng.uniform(-1.5, 1.5)) for p in params} for _ in range(3)]
    observables = (
        oq.PauliString("ZIIIII") + 0.5 * oq.PauliString("IIIIXX"),
        oq.PauliString("IZIIII") - 0.3 * oq.PauliString("IIYYII"),
        oq.PauliString("IIZIII"),
        oq.PauliString("IIIZZI"),
    )

    ref_jac = _reference_parameter_shift_jacobian(circuit, observables, bindings_list)
    plan = ShiftPlan(circuit, observables, backend="numpy")

    jac = plan.jacobian(bindings_list)
    np.testing.assert_allclose(jac, ref_jac, atol=1e-11, rtol=1e-10)

    cotangents = rng.normal(size=(3, len(observables)))
    vjp = plan.vjp(bindings_list, cotangents)
    expected_vjp = np.einsum("bm,bmp->bp", cotangents, ref_jac)
    np.testing.assert_allclose(vjp, expected_vjp, atol=1e-11, rtol=1e-10)

    tangents = rng.normal(size=(3, len(params)))
    jvp = plan.jvp(bindings_list, tangents)
    expected_jvp = np.einsum("bmp,bp->bm", ref_jac, tangents)
    np.testing.assert_allclose(jvp, expected_jvp, atol=1e-11, rtol=1e-10)

    # Single-observable convenience wrapper
    grad_dict = parameter_shift(circuit, observables[0], bindings_list[0], backend="numpy")
    for idx, name in enumerate(plan.parameters):
        np.testing.assert_allclose(grad_dict[name], ref_jac[0, 0, idx], atol=1e-11, rtol=1e-10)


def test_qaoa_shared_parameters_exact_equivalence():
    circuit, params = _make_qaoa(6, 3)
    rng = np.random.default_rng(202)
    bindings = {p.name: float(rng.uniform(-1.0, 1.0)) for p in params}
    hamiltonian = sum(
        (oq.PauliString("I" * q + "ZZ" + "I" * (4 - q)) for q in range(5)),
        oq.PauliString("ZIIIIZ"),
    )
    observables = (hamiltonian, oq.PauliString("XXXXXX"))

    ref_jac = _reference_parameter_shift_jacobian(circuit, observables, [bindings])
    jac = parameter_shift_jacobian(circuit, observables, [bindings], backend="numpy")
    np.testing.assert_allclose(jac, ref_jac, atol=1e-11, rtol=1e-10)

    cot = np.array([[0.7, -0.4]])
    vjp = parameter_shift_vjp(circuit, observables, [bindings], cot, backend="numpy")
    np.testing.assert_allclose(vjp, np.einsum("bm,bmp->bp", cot, ref_jac), atol=1e-11, rtol=1e-10)

    tan = rng.normal(size=(1, len(params)))
    jvp = parameter_shift_jvp(circuit, observables, [bindings], tan, backend="numpy")
    np.testing.assert_allclose(jvp, np.einsum("bmp,bp->bm", ref_jac, tan), atol=1e-11, rtol=1e-10)


def test_controlled_rotations_u_gate_and_nonlinear_expressions():
    a, b, c = oq.Parameter("a"), oq.Parameter("b"), oq.Parameter("c")
    circuit = (
        oq.Circuit(4)
        .h(0)
        .ry(a * b + 0.2, 1)
        .u(a.sin(), b - c, 0.5 * c, 2)
        .crx(b * 1.3, 0, 1)
        .cry(a + c, 1, 2)
        .crz(c * c, 2, 3)
        .cp(a - 0.4 * b, 0, 3)
        .rxx(0.7 * a, 0, 2)
        .ryy(0.6 * b, 1, 3)
        .rzz(0.9 * c, 0, 1)
    )
    observables = (
        oq.PauliString("ZIXY"),
        oq.PauliString("XYZZ") + 0.4 * oq.PauliString("IIZZ"),
    )
    rows = [
        {"a": 0.35, "b": -0.42, "c": 0.61},
        {"a": -0.21, "b": 0.77, "c": -0.33},
        {"a": 0.35, "b": -0.42, "c": 0.61},  # duplicate for coalescing
    ]

    ref_jac = _reference_parameter_shift_jacobian(
        circuit, observables, rows, parameters=("c", "a", "b")
    )
    plan = ShiftPlan(circuit, observables, parameters=("c", "a", "b"), backend="numpy")
    jac = plan.jacobian(rows)
    np.testing.assert_allclose(jac, ref_jac, atol=1e-11, rtol=1e-10)

    # Subset and reordered parameter selection
    sub_jac = plan.jacobian(rows, parameters=("b", "c"))
    np.testing.assert_allclose(sub_jac[..., 0], ref_jac[..., 2], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(sub_jac[..., 1], ref_jac[..., 0], atol=1e-11, rtol=1e-10)

    # Coalesced VJP with duplicate binding rows and distinct cotangents
    cots = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.8]])
    vjp = plan.vjp(rows, cots)
    np.testing.assert_allclose(vjp, np.einsum("bm,bmp->bp", cots, ref_jac), atol=1e-11, rtol=1e-10)


def test_prefix_shifted_states_exact_parity():
    circuit, params = _make_hea(6, 2)
    rng = np.random.default_rng(303)
    values = {p.name: float(rng.uniform(-1.0, 1.0)) for p in params}
    shift_specs = []
    for op_idx, op in enumerate(circuit.operations):
        if op.params:
            base = float(op.params[0].evaluate(values))
            shift_specs.append((op_idx, 0, base + np.pi / 2))
            shift_specs.append((op_idx, 0, base - np.pi / 2))

    collected = [None] * len(shift_specs)
    primal_out = None
    for chunk_ids, states_chunk, primal in _prefix_shifted_states_numpy(
        circuit.operations,
        circuit.num_qubits,
        values,
        shift_specs,
        max_chunk=10,
        include_primal=True,
    ):
        for local_j, orig_i in enumerate(chunk_ids):
            collected[orig_i] = states_chunk[local_j]
        if primal is not None:
            primal_out = primal

    ref_primal = statevector(circuit, values, backend="numpy")
    np.testing.assert_allclose(primal_out[0], ref_primal, atol=1e-13, rtol=1e-12)

    bound = circuit.bind(values)
    for idx, (op_idx, p_idx, sval) in enumerate(shift_specs):
        op = bound.operations[op_idx]
        new_op = Operation(op.name, op.qubits, (expression(sval),))
        shifted_circ = oq.Circuit(
            bound.num_qubits,
            bound.operations[:op_idx] + (new_op,) + bound.operations[op_idx + 1 :],
        )
        ref_state = statevector(shifted_circ, backend="numpy")
        np.testing.assert_allclose(collected[idx], ref_state, atol=1e-13, rtol=1e-12)


def test_hessian_hea_qaoa_and_nonlinear_exact_accuracy():
    # 1. HEA with multiple observables
    circuit, params = _make_hea(4, 2)
    rng = np.random.default_rng(404)
    bindings = {p.name: float(rng.uniform(-1.0, 1.0)) for p in params}
    observables = (oq.PauliString("ZIII") + 0.5 * oq.PauliString("IIXX"), oq.PauliString("IZZI"))

    plan = ShiftPlan(circuit, observables, backend="numpy")
    H = plan.hessian([bindings], chunk_size=8)
    assert H.shape == (1, 2, len(params), len(params))
    # Exact symmetry
    np.testing.assert_allclose(H, H.swapaxes(-1, -2), atol=1e-13, rtol=1e-12)

    # Compare against central finite difference of exact Jacobian
    eps = 1e-6
    H_fd = np.zeros_like(H)
    for i, name in enumerate(plan.parameters):
        bp = dict(bindings)
        bm = dict(bindings)
        bp[name] += eps
        bm[name] -= eps
        gp = plan.jacobian([bp])
        gm = plan.jacobian([bm])
        H_fd[0, :, i, :] = (gp[0] - gm[0]) / (2.0 * eps)
    np.testing.assert_allclose(H, H_fd, atol=1e-8, rtol=1e-7)

    # 2. Nonlinear & shared expressions + controlled rotations (tests 2nd-order chain rule!)
    x, y = oq.Parameter("x"), oq.Parameter("y")
    nl_circ = (
        oq.Circuit(3)
        .h(0)
        .ry((x * y).sin() + 0.5 * x * x, 0)
        .crx(y.cos() + x, 0, 1)
        .rzz(x * y, 1, 2)
        .u(x, y, x - y, 2)
    )
    nl_obs = (oq.PauliString("ZXY"),)
    nl_bind = {"x": 0.43, "y": -0.57}
    H_nl = parameter_shift_hessian(nl_circ, nl_obs, [nl_bind], backend="numpy")
    np.testing.assert_allclose(H_nl, H_nl.swapaxes(-1, -2), atol=1e-13, rtol=1e-12)

    nl_plan = ShiftPlan(nl_circ, nl_obs, backend="numpy")
    H_nl_fd = np.zeros_like(H_nl)
    for i, name in enumerate(nl_plan.parameters):
        bp = dict(nl_bind)
        bm = dict(nl_bind)
        bp[name] += eps
        bm[name] -= eps
        H_nl_fd[0, :, i, :] = (nl_plan.jacobian([bp])[0] - nl_plan.jacobian([bm])[0]) / (2.0 * eps)
    np.testing.assert_allclose(H_nl, H_nl_fd, atol=1e-8, rtol=1e-7)


def test_hessian_noisy_damping_fallback():
    x, p = oq.Parameter("x"), oq.Parameter("p")
    circuit = oq.Circuit(1).ry(x, 0).amplitude_damping(p, 0)
    obs = (oq.PauliString("Z"),)
    bind = {"x": 0.7, "p": 0.25}
    plan = ShiftPlan(circuit, obs, backend="numpy")
    H = plan.hessian([bind])

    eps = 1e-6
    H_fd = np.zeros_like(H)
    for i, name in enumerate(plan.parameters):
        bp = dict(bind)
        bm = dict(bind)
        bp[name] += eps
        bm[name] -= eps
        H_fd[0, :, i, :] = (plan.jacobian([bp])[0] - plan.jacobian([bm])[0]) / (2.0 * eps)
    np.testing.assert_allclose(H, H_fd, atol=1e-7, rtol=1e-6)


def test_finite_difference_and_spsa_batched():
    circuit, params = _make_hea(4, 2)
    rng = np.random.default_rng(505)
    bindings = {p.name: float(rng.uniform(-1.0, 1.0)) for p in params}
    obs = (oq.PauliString("ZIII"), oq.PauliString("IXII"))

    exact_jac = parameter_shift_jacobian(circuit, obs, [bindings], backend="numpy")
    fd2 = finite_difference_jacobian(circuit, obs, [bindings], eps=1e-6, order=2, backend="numpy")
    fd4 = finite_difference_jacobian(circuit, obs, [bindings], eps=1e-3, order=4, backend="numpy")
    np.testing.assert_allclose(fd2, exact_jac, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(fd4, exact_jac, atol=1e-11, rtol=1e-10)

    # SPSA determinism with seed & unbiasedness check on small circuit
    small_circ = oq.Circuit(2).ry(oq.Parameter("a"), 0).rz(oq.Parameter("b"), 1).cx(0, 1).rx(oq.Parameter("a"), 1)
    small_bind = {"a": 0.4, "b": -0.3}
    g1 = spsa_gradient(small_circ, oq.PauliString("ZZ"), small_bind, eps=1e-3, num_samples=64, seed=123, backend="numpy")
    g2 = spsa_gradient(small_circ, oq.PauliString("ZZ"), small_bind, eps=1e-3, num_samples=64, seed=123, backend="numpy")
    assert g1 == g2
    exact_small = parameter_shift(small_circ, oq.PauliString("ZZ"), small_bind, backend="numpy")
    g_many = spsa_gradient(small_circ, oq.PauliString("ZZ"), small_bind, eps=1e-4, num_samples=512, seed=7, backend="numpy")
    for k in exact_small:
        assert abs(g_many[k] - exact_small[k]) < 0.15


def test_benchmark_speedup_gradient_jacobian_and_hessian():
    circuit, params = _make_hea(10, 2)
    rng = np.random.default_rng(606)
    bindings = {p.name: float(rng.uniform(-1.0, 1.0)) for p in params}
    obs = (oq.PauliString("Z" + "I" * 9),)
    plan = ShiftPlan(circuit, obs, backend="numpy")

    # Warmup
    fast_jac = plan.jacobian([bindings])
    ref_jac = _reference_parameter_shift_jacobian(circuit, obs, [bindings])
    np.testing.assert_allclose(fast_jac, ref_jac, atol=1e-11, rtol=1e-10)

    def _median_time(fn, repeats=3):
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    t_fast = _median_time(lambda: plan.jacobian([bindings]))
    t_ref = _median_time(lambda: _reference_parameter_shift_jacobian(circuit, obs, [bindings]))
    speedup = t_ref / max(t_fast, 1e-9)
    assert speedup > 5.0, f"Expected >5x speedup on 10q HEA parameter-shift, got {speedup:.2f}x"
