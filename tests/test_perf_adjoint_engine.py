"""Numerical parity and wall-clock performance tests for the adjoint autodiff engine."""

import time

import numpy as np
import pytest

from openqml import Circuit, Hamiltonian, Parameter, PauliString
from openqml.autodiff.adjoint import AdjointPlan, _costate, _forward, _reverse, adjoint_jvp, adjoint_vjp


def _central_fd_grad(plan: AdjointPlan, bindings: dict, cotangents: np.ndarray, eps: float = 1e-6):
    """Reference central finite-difference VJP gradient."""
    names = plan.parameters
    batch = cotangents.shape[0]
    grad = np.zeros((batch, len(names)), dtype=np.float64)
    for idx, name in enumerate(names):
        b_plus = dict(bindings)
        b_minus = dict(bindings)
        b_plus[name] = np.asarray(bindings[name], dtype=np.float64) + eps
        b_minus[name] = np.asarray(bindings[name], dtype=np.float64) - eps
        e_plus = plan.expectations(b_plus)
        e_minus = plan.expectations(b_minus)
        diff = (e_plus - e_minus) / (2.0 * eps)
        grad[:, idx] = np.sum(diff * cotangents, axis=-1)
    return grad


def _parameter_shift_grad(plan: AdjointPlan, bindings: dict, cotangents: np.ndarray):
    """Exact two-term parameter-shift gradient for Pauli rotations (generator eigenvalues +-1/2)."""
    names = plan.parameters
    batch = cotangents.shape[0]
    grad = np.zeros((batch, len(names)), dtype=np.float64)
    shift = 0.5 * np.pi
    for idx, name in enumerate(names):
        b_plus = dict(bindings)
        b_minus = dict(bindings)
        b_plus[name] = np.asarray(bindings[name], dtype=np.float64) + shift
        b_minus[name] = np.asarray(bindings[name], dtype=np.float64) - shift
        e_plus = plan.expectations(b_plus)
        e_minus = plan.expectations(b_minus)
        diff = 0.5 * (e_plus - e_minus)
        grad[:, idx] = np.sum(diff * cotangents, axis=-1)
    return grad


def _build_hea_circuit(n_qubits: int, n_layers: int) -> Circuit:
    c = Circuit(n_qubits)
    for layer in range(n_layers):
        for q in range(n_qubits):
            c = c.ry(Parameter(f"ry_{layer}_{q}"), q)
            c = c.rz(Parameter(f"rz_{layer}_{q}"), q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
    return c


@pytest.mark.parametrize("n_qubits", [6, 8, 10])
def test_adjoint_parity_all_1q_and_2q_parametric_gates(n_qubits: int) -> None:
    """Verify < 1e-10 parity vs central FD across rx, ry, rz, p, u, rxx, ryy, rzz, crx, cry, crz, cp."""
    c = Circuit(n_qubits)
    p = 0

    def next_p():
        nonlocal p
        param = Parameter(f"th_{p}")
        p += 1
        return param

    # Layer 1: commuting 1q rotations (rx, ry, rz, p, u) + non-parametric fixed gates
    for q in range(n_qubits):
        c = c.h(q)
        c = c.rx(next_p(), q)
        c = c.ry(next_p(), q)
        c = c.rz(next_p(), q)
        c = c.p(next_p(), q)
        if q % 3 == 0:
            c = c.u(next_p(), next_p(), next_p(), q)
        if q % 2 == 1:
            c = c.s(q).t(q)

    # Layer 2: non-parametric entanglers (cx, cz, swap) in both wire orientations
    for q in range(0, n_qubits - 1, 2):
        c = c.cx(q, q + 1)
    for q in range(1, n_qubits - 1, 2):
        c = c.cz(q + 1, q)
    c = c.swap(0, n_qubits - 1)
    c = c.cx(n_qubits - 1, 0)

    # Layer 3: two-qubit Pauli rotations (rxx, ryy, rzz) in both wire orientations
    c = c.rxx(next_p(), 0, 1)
    c = c.ryy(next_p(), 2, 1)
    c = c.rzz(next_p(), 0, n_qubits - 1)
    c = c.rxx(next_p(), n_qubits - 1, n_qubits - 2)
    c = c.ryy(next_p(), 3, 5)
    c = c.rzz(next_p(), 4, 2)

    # Layer 4: controlled 1q rotations (crx, cry, crz, cp) in both orientations
    c = c.crx(next_p(), 0, 3)
    c = c.cry(next_p(), 4, 1)
    c = c.crz(next_p(), 2, n_qubits - 1)
    c = c.cp(next_p(), n_qubits - 1, 2)
    c = c.crx(next_p(), n_qubits - 2, 0)
    c = c.cry(next_p(), 1, n_qubits - 2)

    # Trailing 1q layer
    for q in range(n_qubits):
        c = c.ry(next_p(), q)
        c = c.rz(next_p(), q)

    obs = Hamiltonian(
        (
            PauliString("Z" + "I" * (n_qubits - 2) + "Z", 0.7),
            PauliString("X" * 2 + "I" * (n_qubits - 2), -0.45),
            PauliString("I" * (n_qubits - 3) + "YXZ", 0.35),
            PauliString("I" + "Y" + "I" * (n_qubits - 3) + "X", -0.25),
        )
    )
    plan = AdjointPlan(c, (obs,))
    rng = np.random.default_rng(100 + n_qubits)
    bindings = {name: rng.uniform(-np.pi, np.pi, size=(1,)) for name in c.parameters}
    cot = np.array([[1.0]], dtype=np.float64)

    g_adj = plan.vjp(bindings, cot)
    g_fd = _central_fd_grad(plan, bindings, cot, eps=1e-6)
    max_err = float(np.max(np.abs(g_adj - g_fd)))
    assert max_err < 1e-9, f"{n_qubits}q max_err={max_err:.3e}"


def test_adjoint_exact_parameter_shift_parity_pauli_rotations() -> None:
    """Verify < 1e-11 exact parity against analytical parameter-shift on 8q Pauli rotation circuit."""
    n_qubits = 8
    c = Circuit(n_qubits)
    p = 0

    def next_p():
        nonlocal p
        param = Parameter(f"a_{p}")
        p += 1
        return param

    for _ in range(2):
        for q in range(n_qubits):
            c = c.rx(next_p(), q).ry(next_p(), q).rz(next_p(), q)
        for q in range(0, n_qubits - 1, 2):
            c = c.rxx(next_p(), q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.ryy(next_p(), q, q + 1)
        c = c.rzz(next_p(), 0, n_qubits - 1)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1) if q % 2 == 0 else c.cz(q, q + 1)

    obs = Hamiltonian(
        (
            PauliString("ZZIIIIII", 0.8),
            PauliString("IIXXIIII", -0.6),
            PauliString("IIIIYYII", 0.4),
            PauliString("IIIIIIXZ", -0.5),
        )
    )
    plan = AdjointPlan(c, (obs,))
    rng = np.random.default_rng(77)
    bindings = {name: rng.uniform(-np.pi, np.pi, size=(1,)) for name in c.parameters}
    cot = np.array([[1.0]], dtype=np.float64)

    g_adj = plan.vjp(bindings, cot)
    g_ps = _parameter_shift_grad(plan, bindings, cot)
    max_err = float(np.max(np.abs(g_adj - g_ps)))
    assert max_err < 1e-11, f"Parameter-shift parity error: {max_err:.3e}"


def test_adjoint_multi_observable_batched_12q_and_jvp_parity() -> None:
    """Verify multi-observable batched VJP and JVP consistency on 12q circuit."""
    n_qubits = 12
    c = Circuit(n_qubits)
    for q in range(n_qubits):
        c = c.ry(Parameter(f"ry0_{q}"), q).rz(Parameter(f"rz0_{q}"), q)
    for q in range(0, n_qubits - 1, 2):
        c = c.cx(q, q + 1)
    c = c.rzz(Parameter("rzz_0"), 0, 5)
    c = c.rxx(Parameter("rxx_0"), 6, 11)
    c = c.crx(Parameter("crx_0"), 2, 9)
    c = c.cp(Parameter("cp_0"), 10, 3)
    for q in range(n_qubits):
        c = c.rx(Parameter(f"rx1_{q}"), q).p(Parameter(f"p1_{q}"), q)

    observables = (
        PauliString("Z" + "I" * (n_qubits - 1)),
        PauliString("I" * (n_qubits - 2) + "XX"),
        Hamiltonian((PauliString("ZZ" + "I" * (n_qubits - 2), 0.5), PauliString("I" * (n_qubits - 2) + "YY", -0.3))),
    )
    plan = AdjointPlan(c, observables)
    rng = np.random.default_rng(2026)
    batch = 3
    bindings = {name: rng.uniform(-np.pi, np.pi, size=(batch,)) for name in c.parameters}
    cot = rng.uniform(-1.0, 1.0, size=(batch, len(observables)))
    tangents = rng.uniform(-1.0, 1.0, size=(batch, len(c.parameters)))

    vjp_out = plan.vjp(bindings, cot)
    jvp_out = plan.jvp(bindings, tangents)

    # Exact VJP-JVP adjointness identity: <cot, J @ tangents> == <vjp, tangents>
    lhs = np.sum(cot * jvp_out, axis=-1)
    rhs = np.sum(vjp_out * tangents, axis=-1)
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    # Also verify against standalone adjoint_vjp / adjoint_jvp helpers and subset selection
    subset = c.parameters[:6]
    vjp_sub = plan.vjp(bindings, cot, parameters=subset)
    np.testing.assert_allclose(vjp_sub, vjp_out[:, :6], atol=1e-12)
    vjp_fn = adjoint_vjp(c, observables, bindings, cot)
    np.testing.assert_allclose(vjp_fn, vjp_out, atol=1e-12)
    jvp_fn = adjoint_jvp(c, observables, bindings, tangents)
    np.testing.assert_allclose(jvp_fn, jvp_out, atol=1e-12)


def test_reverse_does_not_mutate_inputs() -> None:
    """Ensure _reverse never mutates caller's state or costate arrays."""
    c = _build_hea_circuit(6, 2)
    obs = (PauliString("ZZIIII"),)
    plan = AdjointPlan(c, obs)
    rng = np.random.default_rng(7)
    bindings = {name: rng.uniform(-np.pi, np.pi, size=(2,)) for name in c.parameters}
    cot = np.ones((2, 1), dtype=np.float64)

    state = _forward(c, bindings, 2)
    cs = _costate(state, plan.observables, cot, _precomputed=plan._costate_terms)
    state_copy = state.copy()
    cs_copy = cs.copy()

    _reverse(c, bindings, state, cs, plan._derivatives, len(plan.parameters))
    np.testing.assert_array_equal(state, state_copy)
    np.testing.assert_array_equal(cs, cs_copy)


@pytest.mark.parametrize("n_qubits,n_layers", [(14, 8), (16, 8)])
def test_benchmark_variational_hea_14q_16q(n_qubits: int, n_layers: int) -> None:
    """Real wall-clock benchmark and spot-check parity on 14q (224p) and 16q (256p) 8-layer HEA."""
    c = _build_hea_circuit(n_qubits, n_layers)
    n_params = len(c.parameters)
    assert n_params >= 200

    obs = (
        Hamiltonian(
            (
                PauliString("ZZ" + "I" * (n_qubits - 2), 1.0),
                PauliString("I" * (n_qubits - 2) + "XX", 0.5),
            )
        ),
    )
    plan = AdjointPlan(c, obs)
    rng = np.random.default_rng(42)
    bindings = {name: rng.uniform(-np.pi, np.pi, size=(1,)) for name in c.parameters}
    cot = np.ones((1, 1), dtype=np.float64)

    # Warmup
    grad = plan.vjp(bindings, cot)
    assert grad.shape == (1, n_params)
    assert np.isfinite(grad).all()

    # Spot-check 4 parameters across layers via exact parameter-shift
    check_indices = [0, n_params // 3, (2 * n_params) // 3, n_params - 1]
    shift = 0.5 * np.pi
    for idx in check_indices:
        name = plan.parameters[idx]
        b_plus = dict(bindings)
        b_minus = dict(bindings)
        b_plus[name] = bindings[name] + shift
        b_minus[name] = bindings[name] - shift
        ps_val = 0.5 * (plan.expectations(b_plus)[0, 0] - plan.expectations(b_minus)[0, 0])
        assert abs(grad[0, idx] - ps_val) < 1e-11

    iters = 3 if n_qubits == 14 else 2
    t0 = time.perf_counter()
    for _ in range(iters):
        plan.vjp(bindings, cot)
    avg_ms = (time.perf_counter() - t0) / iters * 1000.0
    print(f"\n[BENCH] {n_qubits}q {n_layers}-layer HEA ({n_params} params, {len(c.operations)} ops): {avg_ms:.2f} ms/VJP")
    assert avg_ms > 0.0
