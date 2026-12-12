"""Correctness, gradient, steady-state, and performance tests for open-system Lindblad dynamics."""

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.qml.lindblad import (
    effective_hamiltonian,
    lindblad_rhs,
    lindblad_rk4,
    lindblad_steady_state,
)


_PAULIS = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _pauli_matrix(word):
    out = np.ones((1, 1), dtype=np.complex128)
    for ch in word:
        out = np.kron(out, _PAULIS[ch])
    return out


def _damping_op(site, num_qubits):
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    out = np.ones((1, 1), dtype=np.complex128)
    for q in range(num_qubits):
        out = np.kron(out, sm if q == site else _PAULIS["I"])
    return out


def _reference_splitting_step(plan, rho, h_vec, r_vec, dt):
    """Independent dense-matrix reference for symmetric CPTP Strang splitting."""
    d = 1 << plan.num_qubits
    eye = np.eye(d, dtype=np.complex128)

    def apply_comp(cur, comp, step_dt):
        kind, idx, payload, scale = comp
        if kind == "hamiltonian":
            p_mat = _pauli_matrix(payload)
            theta = float(h_vec[idx]) * float(scale) * float(step_dt)
            u = np.cos(theta) * eye - 1j * np.sin(theta) * p_mat
            return u @ cur @ u.conj().T
        if kind == "pauli":
            p_mat = _pauli_matrix(payload)
            prob = -0.5 * np.expm1(-2.0 * float(r_vec[idx]) * (float(scale) ** 2) * float(step_dt))
            return (1.0 - prob) * cur + prob * (p_mat @ cur @ p_mat)
        exposure = float(r_vec[idx]) * float(step_dt)
        prob = -np.expm1(-exposure)
        surv = np.exp(-0.5 * exposure)
        k0 = np.diag([1.0, surv]).astype(np.complex128)
        k1 = np.array([[0.0, np.sqrt(max(0.0, prob))], [0.0, 0.0]], dtype=np.complex128)
        k0_full = np.ones((1, 1), dtype=np.complex128)
        k1_full = np.ones((1, 1), dtype=np.complex128)
        for q in range(plan.num_qubits):
            k0_full = np.kron(k0_full, k0 if q == payload else _PAULIS["I"])
            k1_full = np.kron(k1_full, k1 if q == payload else _PAULIS["I"])
        return k0_full @ cur @ k0_full.conj().T + k1_full @ cur @ k1_full.conj().T

    cur = rho.copy()
    if plan._commuting:
        for comp in plan._components:
            cur = apply_comp(cur, comp, dt)
        return cur
    sub_dt = dt / plan.substeps
    for _ in range(plan.substeps):
        for comp in plan._components[:-1]:
            cur = apply_comp(cur, comp, 0.5 * sub_dt)
        if plan._components:
            cur = apply_comp(cur, plan._components[-1], sub_dt)
        for comp in reversed(plan._components[:-1]):
            cur = apply_comp(cur, comp, 0.5 * sub_dt)
    return cur


def _dense_liouvillian(plan, h_vec, r_vec):
    d = 1 << plan.num_qubits
    eye = np.eye(d, dtype=np.complex128)
    ham = sum(
        (
            float(val) * float(term.coefficient) * _pauli_matrix(term.paulis)
            for val, term in zip(h_vec, plan.hamiltonians, strict=True)
        ),
        np.zeros((d, d), dtype=np.complex128),
    )
    gen = -1j * (np.kron(ham, eye) - np.kron(eye, ham.T))
    jumps = [float(term.coefficient) * _pauli_matrix(term.paulis) for term in plan.pauli_jumps]
    jumps.extend(_damping_op(site, plan.num_qubits) for site in plan.damping_qubits)
    for rate, op in zip(r_vec, jumps, strict=True):
        op2 = op.conj().T @ op
        gen += float(rate) * (
            np.kron(op, op.conj()) - 0.5 * np.kron(op2, eye) - 0.5 * np.kron(eye, op2.T)
        )
    return gen


def _bench_median(fn, repeats=5, warmup=1):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys; "
        "import openqml, openqml.qml, openqml.qml.lindblad; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = sorted(forbidden.intersection(sys.modules)); "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4])
def test_plan_evolve_matches_dense_reference_to_machine_precision(num_qubits):
    rng = np.random.default_rng(100 + num_qubits)
    if num_qubits == 1:
        hams = ("X", "Y", "Z")
        jumps = ("X", "Y", "Z")
        obs = ("X", "Y", "Z")
    else:
        hams = (
            "X" + "I" * (num_qubits - 1),
            "Y" + "I" * (num_qubits - 1),
            "Z" + "I" * (num_qubits - 1),
            "XX" + "I" * (num_qubits - 2),
            "YZ" + "I" * (num_qubits - 2),
            "ZZ" + "I" * (num_qubits - 2),
        )
        jumps = (
            "Z" + "I" * (num_qubits - 1),
            "X" + "I" * (num_qubits - 1),
            "XY" + "I" * (num_qubits - 2),
            "ZZ" + "I" * (num_qubits - 2),
        )
        obs = (
            oq.PauliString("Z" + "I" * (num_qubits - 1), 1.5),
            oq.PauliString("X" + "I" * (num_qubits - 1), -0.7),
            oq.PauliString("YZ" + "I" * (num_qubits - 2), 0.9),
            oq.PauliString("ZZ" + "I" * (num_qubits - 2), 2.0),
        )
    damping = tuple(range(min(num_qubits, 2)))
    plan = oq.LindbladPlan(
        num_qubits,
        hamiltonians=hams,
        pauli_jumps=jumps,
        damping_qubits=damping,
        observables=obs,
        substeps=4,
    )
    d = 1 << num_qubits
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())

    h = rng.normal(0.0, 0.35, size=(3, len(plan.hamiltonians)))
    r = rng.uniform(0.02, 0.25, size=(3, plan.num_rates))
    dts = np.array([0.15, 0.25, 0.2])

    res = plan.evolve(h, r, dts, state=rho0)

    ref_rho = rho0.copy()
    ref_outs = np.empty((3, len(plan.observables)), dtype=np.float64)
    obs_mats = [float(o.coefficient) * _pauli_matrix(o.paulis) for o in plan.observables]
    for t_idx in range(3):
        ref_rho = _reference_splitting_step(plan, ref_rho, h[t_idx], r[t_idx], dts[t_idx])
        for oi, omat in enumerate(obs_mats):
            ref_outs[t_idx, oi] = float(np.trace(omat @ ref_rho).real)

    assert np.max(np.abs(res.state - ref_rho)) < 1e-13
    assert np.max(np.abs(res.outputs - ref_outs)) < 1e-13
    assert abs(np.trace(res.state) - 1.0) < 1e-13
    assert np.max(np.abs(res.state - res.state.conj().T)) < 1e-13
    assert np.linalg.eigvalsh(0.5 * (res.state + res.state.conj().T)).min() >= -1e-12


def test_batched_masked_evolution_matches_unbatched_reference():
    rng = np.random.default_rng(7)
    plan = oq.LindbladPlan(
        3,
        hamiltonians=("XXI", "IYY", "ZZI", "IIZ"),
        pauli_jumps=("ZII", "XYI"),
        damping_qubits=(0, 2),
        observables=("ZII", "IZI", "XXZ", "YIY"),
        substeps=3,
    )
    batch, steps = 4, 3
    h = rng.normal(0.0, 0.3, size=(batch, steps, len(plan.hamiltonians)))
    r = rng.uniform(0.02, 0.15, size=(batch, steps, plan.num_rates))
    mask = np.array(
        [
            [True, True, True],
            [True, False, True],
            [False, False, False],
            [True, True, False],
        ]
    )
    res_batched = plan.evolve(h, r, 0.2, mask=mask)
    for b in range(batch):
        res_single = plan.evolve(h[b], r[b], 0.2, mask=mask[b])
        assert np.max(np.abs(res_batched.state[b] - res_single.state)) < 1e-13
        assert np.max(np.abs(res_batched.outputs[b] - res_single.outputs)) < 1e-13


def test_cross_backend_equivalence_and_gradients():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    rng = np.random.default_rng(19)
    plan = oq.LindbladPlan(
        2,
        hamiltonians=("XI", "IY", "ZZ", "XY"),
        pauli_jumps=("ZI", "XX"),
        damping_qubits=(0, 1),
        observables=("ZI", "IZ", "XX", "YY"),
        substeps=3,
    )
    h_np = rng.normal(0.0, 0.3, size=(2, len(plan.hamiltonians)))
    r_np = rng.uniform(0.05, 0.2, size=(2, plan.num_rates))
    dt_np = np.array([0.2, 0.3])

    res_np = plan.evolve(h_np, r_np, dt_np, backend="numpy")

    h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
    r_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
    res_t = plan.evolve(h_t, r_t, torch.tensor(dt_np, dtype=torch.float64), backend="torch")
    assert np.max(np.abs(res_t.state.detach().numpy() - res_np.state)) < 1e-13
    assert np.max(np.abs(res_t.outputs.detach().numpy() - res_np.outputs)) < 1e-13

    # Verify PyTorch gradients against central finite differences
    loss = res_t.outputs.sum()
    loss.backward()
    eps = 1e-6
    for idx in np.ndindex(h_np.shape):
        hp = h_np.copy()
        hm = h_np.copy()
        hp[idx] += eps
        hm[idx] -= eps
        fd = (
            plan.evolve(hp, r_np, dt_np).outputs.sum()
            - plan.evolve(hm, r_np, dt_np).outputs.sum()
        ) / (2.0 * eps)
        assert abs(float(h_t.grad[idx]) - fd) < 1e-7

    # Verify JAX forward and jit(grad)
    h_j = jnp.asarray(h_np, dtype=jnp.float32)
    r_j = jnp.asarray(r_np, dtype=jnp.float32)
    dt_j = jnp.asarray(dt_np, dtype=jnp.float32)
    res_j = plan.evolve(h_j, r_j, dt_j, backend="jax")
    assert np.max(np.abs(np.asarray(res_j.state) - res_np.state)) < 1e-5
    assert np.max(np.abs(np.asarray(res_j.outputs) - res_np.outputs)) < 1e-5

    grad_h = jax.jit(
        jax.grad(lambda hv: plan.evolve(hv, r_j, dt_j, backend="jax").outputs.sum())
    )(h_j)
    assert np.all(np.isfinite(np.asarray(grad_h)))
    assert np.max(np.abs(np.asarray(grad_h) - h_t.grad.detach().numpy())) < 2e-5


def test_effective_hamiltonian_rhs_and_rk4_equivalence():
    rng = np.random.default_rng(123)
    d, k = 8, 5
    raw = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ham = 0.2 * (raw + raw.conj().T)
    jumps = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * 0.15 for _ in range(k)]
    rates = rng.uniform(0.05, 0.3, size=k)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())

    def naive_rhs(rho):
        out = -1j * (ham @ rho - rho @ ham)
        for g, op in zip(rates, jumps, strict=True):
            op_d = op.conj().T
            op2 = op_d @ op
            out += g * (op @ rho @ op_d - 0.5 * (op2 @ rho + rho @ op2))
        return out

    h_eff = effective_hamiltonian(ham, jumps, rates)
    rhs_fast = lindblad_rhs(rho0, ham, jumps, rates, h_eff=h_eff, hermitian=True)
    rhs_ref = naive_rhs(rho0)
    assert np.max(np.abs(rhs_fast - rhs_ref)) < 1e-14

    # Non-Hermitian input with hermitian=False
    non_herm = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    assert np.max(np.abs(lindblad_rhs(non_herm, ham, jumps, rates, hermitian=False) - naive_rhs(non_herm))) < 1e-14

    # RK4 vs naive RK4
    dt, steps = 0.02, 25
    traj = lindblad_rk4(rho0, ham, jumps, rates, dt=dt, steps=steps, return_trajectory=True)
    assert traj.shape == (steps + 1, d, d)

    ref = rho0.copy()
    for _ in range(steps):
        k1 = naive_rhs(ref)
        k2 = naive_rhs(ref + 0.5 * dt * k1)
        k3 = naive_rhs(ref + 0.5 * dt * k2)
        k4 = naive_rhs(ref + dt * k3)
        ref = ref + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)

    assert np.max(np.abs(traj[-1] - ref)) < 1e-13
    for state in traj:
        assert abs(np.trace(state) - 1.0) < 1e-13
        assert np.max(np.abs(state - state.conj().T)) < 1e-14
        assert np.linalg.eigvalsh(state).min() >= -1e-12


@pytest.mark.parametrize("num_qubits", [2, 3, 4])
def test_matrix_free_liouvillian_and_steady_state_exact(num_qubits):
    rng = np.random.default_rng(200 + num_qubits)
    hams = tuple("I" * i + "XX" + "I" * (num_qubits - 2 - i) for i in range(num_qubits - 1)) + tuple(
        "I" * i + "Z" + "I" * (num_qubits - 1 - i) for i in range(num_qubits)
    )
    jumps = tuple("I" * i + "Z" + "I" * (num_qubits - 1 - i) for i in range(num_qubits))
    plan = oq.LindbladPlan(
        num_qubits,
        hamiltonians=hams,
        pauli_jumps=jumps,
        damping_qubits=tuple(range(num_qubits)),
    )
    h_vec = rng.normal(0.0, 0.4, size=len(plan.hamiltonians))
    r_vec = rng.uniform(0.1, 0.35, size=plan.num_rates)

    d = 1 << num_qubits
    l_dense = _dense_liouvillian(plan, h_vec, r_vec)

    # Verify matrix-free liouvillian_action matches dense superoperator
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    expected_action = (l_dense @ rho.ravel()).reshape(d, d)
    actual_action = plan.liouvillian_action(rho, h_vec, r_vec, hermitian=True)
    assert np.max(np.abs(actual_action - expected_action)) < 1e-13

    # Dense reference steady state
    mat = l_dense.copy()
    mat[0, :] = np.eye(d, dtype=np.complex128).ravel()
    rhs = np.zeros(d * d, dtype=np.complex128)
    rhs[0] = 1.0
    rho_ss_dense = np.linalg.solve(mat, rhs).reshape(d, d)

    # Plan matrix-free steady state
    rho_ss = plan.steady_state(h_vec, r_vec, tol=1e-13)
    assert np.max(np.abs(rho_ss - rho_ss_dense)) < 1e-12
    assert abs(np.trace(rho_ss) - 1.0) < 1e-13
    assert np.max(np.abs(rho_ss - rho_ss.conj().T)) < 1e-14
    assert np.linalg.eigvalsh(rho_ss).min() >= -1e-12
    assert np.linalg.norm(plan.liouvillian_action(rho_ss, h_vec, r_vec)) < 1e-11

    # General matrix-free steady state
    ham_dense = sum(
        (
            float(v) * float(term.coefficient) * _pauli_matrix(term.paulis)
            for v, term in zip(h_vec, plan.hamiltonians, strict=True)
        ),
        np.zeros((d, d), dtype=np.complex128),
    )
    jump_mats = [float(t.coefficient) * _pauli_matrix(t.paulis) for t in plan.pauli_jumps] + [
        _damping_op(s, num_qubits) for s in plan.damping_qubits
    ]
    rho_ss_gen = lindblad_steady_state(ham_dense, jump_mats, r_vec, tol=1e-13)
    assert np.max(np.abs(rho_ss_gen - rho_ss_dense)) < 1e-12


def test_benchmark_rk4_effective_hamiltonian_speedup():
    rng = np.random.default_rng(42)
    d, k = 32, 10
    raw = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ham = 0.1 * (raw + raw.conj().T)
    jumps = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * 0.05 for _ in range(k)]
    rates = rng.uniform(0.05, 0.2, size=k)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())

    def naive_rhs(rho):
        out = -1j * (ham @ rho - rho @ ham)
        for g, op in zip(rates, jumps, strict=True):
            op_d = op.conj().T
            op2 = op_d @ op
            out += g * (op @ rho @ op_d - 0.5 * (op2 @ rho + rho @ op2))
        return out

    def naive_rk4():
        rho = rho0.copy()
        dt = 0.01
        for _ in range(30):
            k1 = naive_rhs(rho)
            k2 = naive_rhs(rho + 0.5 * dt * k1)
            k3 = naive_rhs(rho + 0.5 * dt * k2)
            k4 = naive_rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
        return rho

    t_naive = _bench_median(naive_rk4, repeats=3, warmup=1)
    t_opt = _bench_median(
        lambda: lindblad_rk4(rho0, ham, jumps, rates, dt=0.01, steps=30), repeats=3, warmup=1
    )
    assert t_opt < t_naive


def test_benchmark_5q_matrix_free_steady_state_speedup():
    plan5 = oq.LindbladPlan(
        5,
        hamiltonians=("XXIII", "IXXII", "IIXXI", "IIIXX", "ZIIII", "IZIII", "IIZII", "IIIZI", "IIIIZ"),
        pauli_jumps=("ZIIII", "IZIII", "IIZII", "IIIZI", "IIIIZ"),
        damping_qubits=(0, 1, 2, 3, 4),
    )
    h5 = np.array([0.4, 0.3, 0.5, 0.35, 0.2, -0.1, 0.3, -0.2, 0.15])
    r5 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.25, 0.35, 0.2, 0.3])

    def dense_solve():
        l_mat = _dense_liouvillian(plan5, h5, r5)
        l_mat[0, :] = np.eye(32, dtype=np.complex128).ravel()
        rhs = np.zeros(1024, dtype=np.complex128)
        rhs[0] = 1.0
        return np.linalg.solve(l_mat, rhs).reshape(32, 32)

    t_dense = _bench_median(dense_solve, repeats=3, warmup=1)
    t_mf = _bench_median(lambda: plan5.steady_state(h5, r5), repeats=3, warmup=1)
    rho_d = dense_solve()
    rho_mf = plan5.steady_state(h5, r5)
    assert np.max(np.abs(rho_d - rho_mf)) < 1e-12
    assert t_mf < t_dense
