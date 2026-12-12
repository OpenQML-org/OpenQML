"""Correctness, lazy-import, and performance tests for openqml.qml.training."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.ir.core import Circuit, Parameter
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.qml.training import (
    IterativeQuantumPhaseEstimator,
    KroneckerQuantumNaturalGradient,
    QuantumHamiltonianLearning,
    QuantumKrylovSolver,
    QuantumKrylovSubspaceSolver,
    QuantumNaturalSPSA,
    QuantumSingularValueTransformation,
    QuantumSubspaceExpansion,
    QuantumThermalizer,
    VariationalQITE,
    VariationalQuantumDeflation,
    VariationalQuantumLinearSolver,
    _batched_forward_states,
    _batched_unitaries,
    _fast_pauli_matrix,
    _pauli_action_plan,
)
from openqml.sim.dense import statevector


def _make_hea(n_qubits: int, layers: int) -> tuple[Circuit, int]:
    circuit = Circuit(n_qubits)
    idx = 0
    for _ in range(layers):
        for q in range(n_qubits):
            circuit = circuit.ry(Parameter(f"p{idx}"), q)
            idx += 1
            circuit = circuit.rz(Parameter(f"p{idx}"), q)
            idx += 1
        for q in range(n_qubits - 1):
            circuit = circuit.cx(q, q + 1)
    return circuit, idx


def _make_ising_hamiltonian(n_qubits: int) -> Hamiltonian:
    terms = []
    for q in range(n_qubits - 1):
        chars = ["I"] * n_qubits
        chars[q] = "Z"
        chars[q + 1] = "Z"
        terms.append(PauliString("".join(chars), -0.8))
    for q in range(n_qubits):
        chars = ["I"] * n_qubits
        chars[q] = "X"
        terms.append(PauliString("".join(chars), -0.5))
        chars_z = ["I"] * n_qubits
        chars_z[q] = "Z"
        terms.append(PauliString("".join(chars_z), 0.2 * (q + 1)))
    return Hamiltonian(tuple(terms))


def _ref_pauli_matrix(word: str) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in word:
        out = np.kron(out, mats[ch])
    return out


def test_strict_lazy_imports_for_training():
    code = (
        "import sys, openqml, openqml.qml, openqml.qml.training\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pauli_action_plan_and_fast_matrix_equivalence():
    rng = np.random.default_rng(101)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    for word in ("IIII", "XYZI", "ZYXW"[:3] + "Z", "YYYY", "ZXIX"):
        if any(c not in "IXYZ" for c in word):
            continue
        ref = _ref_pauli_matrix(word)
        fast_mat = _fast_pauli_matrix(word)
        np.testing.assert_allclose(fast_mat, ref, atol=1e-14, rtol=0.0)
        partner, coeff = _pauli_action_plan(word)
        np.testing.assert_allclose(coeff * psi[partner], ref @ psi, atol=1e-14, rtol=0.0)


def test_batched_forward_states_and_unitaries_equivalence():
    circuit, n_p = _make_hea(3, 2)
    circuit_ph = circuit.with_global_phase(0.37)
    params = tuple(circuit.parameters)
    rng = np.random.default_rng(123)
    batch = rng.uniform(-1.0, 1.0, size=(5, n_p))

    states = _batched_forward_states(circuit_ph, params, batch)
    for i in range(5):
        bind = {name: float(val) for name, val in zip(params, batch[i])}
        ref_sv = np.asarray(statevector(circuit_ph.bind(bind)), dtype=np.complex128).reshape(-1)
        np.testing.assert_allclose(states[i], ref_sv, atol=1e-12, rtol=0.0)

    unitaries = _batched_unitaries(circuit_ph, params, batch[:3])
    for i in range(3):
        bind = {name: float(val) for name, val in zip(params, batch[i])}
        bound = circuit_ph.bind(bind)
        u_ref = np.empty((8, 8), dtype=np.complex128)
        for x in range(8):
            prep = Circuit(3)
            for q in range(3):
                if (x >> (2 - q)) & 1:
                    prep = prep.x(q)
            for op in bound.operations:
                prep = prep.append(op)
            if bound.global_phase.constant:
                prep = prep.with_global_phase(bound.global_phase.constant)
            u_ref[:, x] = np.asarray(statevector(prep), dtype=np.complex128).reshape(-1)
        np.testing.assert_allclose(unitaries[i], u_ref, atol=1e-12, rtol=0.0)


def test_qnspsa_exact_metric_and_fast_fallback_parity():
    circuit, n_p = _make_hea(4, 2)
    ham = _make_ising_hamiltonian(4)
    init = np.linspace(0.1, 0.5, n_p)

    opt_fast = QuantumNaturalSPSA(
        circuit, ham, lr=0.1, perturbation=0.05, regularization=0.05, resamplings=2, seed=7
    )
    opt_ref = QuantumNaturalSPSA(
        circuit, ham, lr=0.1, perturbation=0.05, regularization=0.05, resamplings=2, seed=7
    )
    opt_ref._fast_path = False

    m_fast, n_f1 = opt_fast.estimate_metric_sample(init, np.random.default_rng(7))
    m_ref, n_f2 = opt_ref.estimate_metric_sample(init, np.random.default_rng(7))
    assert n_f1 == n_f2 == 8
    np.testing.assert_allclose(m_fast, m_ref, atol=1e-12, rtol=0.0)

    res_fast = opt_fast.minimize(init, steps=4)
    res_ref = opt_ref.minimize(init, steps=4)
    np.testing.assert_allclose(res_fast.parameters, res_ref.parameters, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(res_fast.loss_history, res_ref.loss_history, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(res_fast.metric_estimate, res_ref.metric_estimate, atol=1e-10, rtol=0.0)
    assert res_fast.total_energy_evals == res_ref.total_energy_evals
    assert res_fast.total_fidelity_evals == res_ref.total_fidelity_evals


def test_varqite_plan_reuse_and_exact_equivalence():
    circuit, n_p = _make_hea(3, 2)
    ham = _make_ising_hamiltonian(3)
    init = np.linspace(0.1, 0.4, n_p)

    qite = VariationalQITE(circuit, ham, backend="dense", regularization=1e-2, integrator="heun")
    res1 = qite.evolve(init, tau_final=0.6, steps=6)
    plan_id = id(qite._adjoint_plan)
    metric_id = id(qite._metric_plan)
    res2 = qite.evolve(init, tau_final=0.6, steps=6)

    assert id(qite._adjoint_plan) == plan_id
    assert id(qite._metric_plan) == metric_id
    np.testing.assert_allclose(res1.parameters, res2.parameters, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(res1.energy_history, res2.energy_history, atol=1e-14, rtol=0.0)
    assert res1.final_energy < res1.initial_energy


def test_vqd_batched_step_matches_unbatched_reference():
    circuit, _ = _make_hea(3, 1)
    ham = _make_ising_hamiltonian(3)

    class _UnbatchedVQD(VariationalQuantumDeflation):
        def _statevector(self, theta):
            return super()._statevector(theta)

    res_fast_1 = VariationalQuantumDeflation(circuit, ham, num_states=2, seed=11).run(
        steps=1, lr=0.08, restarts=1
    )
    res_ref_1 = _UnbatchedVQD(circuit, ham, num_states=2, seed=11).run(
        steps=1, lr=0.08, restarts=1
    )
    np.testing.assert_allclose(res_fast_1.eigenvalues, res_ref_1.eigenvalues, atol=1e-10, rtol=0.0)
    for p_fast, p_ref in zip(res_fast_1.parameters_list, res_ref_1.parameters_list):
        np.testing.assert_allclose(p_fast, p_ref, atol=1e-10, rtol=0.0)

    res_fast = VariationalQuantumDeflation(circuit, ham, num_states=2, seed=11).run(
        steps=10, lr=0.08, restarts=1
    )
    res_ref = _UnbatchedVQD(circuit, ham, num_states=2, seed=11).run(
        steps=10, lr=0.08, restarts=1
    )
    np.testing.assert_allclose(res_fast.eigenvalues, res_ref.eigenvalues, atol=1e-8, rtol=0.0)
    for p_fast, p_ref in zip(res_fast.parameters_list, res_ref.parameters_list):
        np.testing.assert_allclose(p_fast, p_ref, atol=1e-7, rtol=0.0)
    for h_fast, h_ref in zip(res_fast.loss_histories, res_ref.loss_histories):
        np.testing.assert_allclose(h_fast, h_ref, atol=1e-8, rtol=0.0)


def test_quantum_thermalizer_batched_matches_unbatched_reference():
    circuit, _ = _make_hea(3, 1)
    ham = _make_ising_hamiltonian(3)
    init_phi = np.array([0.4, -0.3, 0.2], dtype=np.float64)

    class _UnbatchedThermalizer(QuantumThermalizer):
        def _unitary(self, theta):
            return super()._unitary(theta)

    res_fast_1 = QuantumThermalizer(circuit, ham, beta=1.5).prepare(
        init_latent_logits=init_phi, steps=1, lr=0.15, seed=5
    )
    res_ref_1 = _UnbatchedThermalizer(circuit, ham, beta=1.5).prepare(
        init_latent_logits=init_phi, steps=1, lr=0.15, seed=5
    )
    np.testing.assert_allclose(
        res_fast_1.free_energy_history, res_ref_1.free_energy_history, atol=1e-10, rtol=0.0
    )
    np.testing.assert_allclose(
        res_fast_1.latent_logits, res_ref_1.latent_logits, atol=1e-10, rtol=0.0
    )

    res_fast = QuantumThermalizer(circuit, ham, beta=1.5).prepare(
        init_latent_logits=init_phi, steps=6, lr=0.15, seed=5
    )
    res_ref = _UnbatchedThermalizer(circuit, ham, beta=1.5).prepare(
        init_latent_logits=init_phi, steps=6, lr=0.15, seed=5
    )
    np.testing.assert_allclose(res_fast.circuit_params, res_ref.circuit_params, atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(res_fast.latent_logits, res_ref.latent_logits, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(
        res_fast.free_energy_history, res_ref.free_energy_history, atol=1e-8, rtol=0.0
    )
    assert res_fast.free_energy <= res_fast.free_energy_history[0]


def test_vqls_cached_plan_and_bfgs_convergence():
    circuit, _ = _make_hea(3, 2)
    rng = np.random.default_rng(13)
    mat = rng.normal(size=(8, 8))
    a_mat = (mat.T @ mat) / 8.0 + 1.5 * np.eye(8)
    b_vec = rng.normal(size=(8,))

    solver = VariationalQuantumLinearSolver(
        circuit, cost_type="local", steps=40, lr=0.08, use_bfgs_polish=True, seed=13
    )
    r1 = solver.solve(a_mat, b_vec)
    cached_plan = solver._cached_adjoint_plan
    assert cached_plan is not None
    r2 = solver.solve(a_mat, b_vec)
    assert solver._cached_adjoint_plan is cached_plan
    np.testing.assert_allclose(r1.solution_state, r2.solution_state, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(r1.cost_history, r2.cost_history, atol=1e-14, rtol=0.0)
    assert r1.cost_history[-1] < r1.cost_history[0] * 0.25


def test_krylov_trotter_and_exact_equivalence():
    ham = _make_ising_hamiltonian(4)
    init = Circuit(4).h(0).h(1).h(2).h(3)

    res_trot = QuantumKrylovSolver(
        ham, krylov_dim=8, dt=0.25, evolution="trotter", trotter_steps=4
    ).solve(init)
    res_exact = QuantumKrylovSolver(ham, krylov_dim=8, dt=0.25, evolution="exact").solve(init)

    _, h_mat = QuantumKrylovSolver(ham)._hamiltonian_terms_and_matrix(4)
    true_e0 = float(np.linalg.eigvalsh(h_mat)[0])
    assert abs(res_exact.ground_energy - true_e0) < 1e-4
    assert abs(res_trot.ground_energy - true_e0) < 1e-2

    psi0 = np.ones(16, dtype=np.complex128) / 4.0
    sub = QuantumKrylovSubspaceSolver(krylov_dim=8, dt=0.25).solve_dense(h_mat, psi0)
    assert abs(sub.ground_energy - res_exact.ground_energy) < 1e-10


def test_qse_pure_and_density_matrix_exact_equivalence():
    ham = _make_ising_hamiltonian(3)
    rng = np.random.default_rng(17)
    x_mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = x_mat @ x_mat.conj().T
    rho /= np.trace(rho)

    qse = QuantumSubspaceExpansion(ham)
    res = qse.solve(rho)

    # Direct reference calculation for S_ab and H_ab
    h_mat = qse._hamiltonian_matrix()
    e_mats = [_ref_pauli_matrix(w) for w in qse.excitations]
    k_dim = len(e_mats)
    s_ref = np.empty((k_dim, k_dim), dtype=np.complex128)
    h_ref = np.empty((k_dim, k_dim), dtype=np.complex128)
    for a in range(k_dim):
        for b in range(k_dim):
            s_ref[a, b] = np.trace(rho @ e_mats[a].conj().T @ e_mats[b])
            h_ref[a, b] = np.trace(rho @ e_mats[a].conj().T @ h_mat @ e_mats[b])
    np.testing.assert_allclose(res.overlap_matrix, s_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(res.hamiltonian_subspace, h_ref, atol=1e-13, rtol=0.0)

    sv = rng.normal(size=8) + 1j * rng.normal(size=8)
    sv /= np.linalg.norm(sv)
    res_pure = qse.solve(sv)
    assert res_pure.ground_energy <= res_pure.raw_energy + 1e-12


def test_qhl_exact_commutator_recovery():
    paulis = ("ZZI", "IZZ", "XII", "IXI", "IIX", "ZII")
    true_coeffs = {"ZZI": -0.7, "IZZ": 0.4, "XII": -0.5, "IXI": 0.3, "IIX": -0.2, "ZII": 0.6}
    qhl = QuantumHamiltonianLearning(paulis, dt=1e-3, seed=19)
    res = qhl.learn(true_coeffs)
    assert res.max_abs_error is not None and res.max_abs_error < 1e-5
    for p, c in true_coeffs.items():
        assert abs(res.estimated_coefficients[p] - c) < 1e-5


def test_qsvt_iqpe_and_kfac_exact_equivalence():
    qsvt = QuantumSingularValueTransformation(degree=5)
    phases, max_err = qsvt.synthesize_phases(lambda x: 0.5 * x**3, steps=120, restarts=2, seed=23)
    assert max_err < 1e-2
    res_qsvt = qsvt.apply(0.4 * np.eye(8), np.ones(8) / math.sqrt(8), phases)
    expected = 0.5 * (0.4**3) * (np.ones(8) / math.sqrt(8))
    np.testing.assert_allclose(res_qsvt.transformed_state, expected, atol=1e-2)

    theta_true = 0.3125  # 5/16 exact binary
    u_mat = np.diag([1.0, np.exp(2.0j * math.pi * theta_true)])
    res_iqpe = IterativeQuantumPhaseEstimator(num_bits=6).estimate(
        u_mat, np.array([0.0, 1.0], dtype=np.complex128)
    )
    assert abs(res_iqpe.phase - theta_true) < 1e-12

    rng = np.random.default_rng(29)
    acts = rng.normal(size=(32, 16))
    grads = rng.normal(size=(32, 16))
    w_grad = rng.normal(size=(16, 16))
    kfac = KroneckerQuantumNaturalGradient(damping=1e-2, ema_decay=0.9, kl_clip=1e-2)
    kfac.update_factors(acts, grads)
    nat, norm_sq = kfac.precondition_gradient(w_grad, lr=0.1, apply_kl_clip=False)
    gamma = math.sqrt(1e-2)
    a_cov = (acts.T @ acts) / 32.0
    g_cov = (grads.T @ grads) / 32.0
    nat_ref = np.linalg.solve(
        g_cov + gamma * np.eye(16),
        np.linalg.solve(a_cov + gamma * np.eye(16), w_grad.T).T,
    )
    np.testing.assert_allclose(nat, nat_ref, atol=1e-12, rtol=0.0)
    assert abs(norm_sq - float(np.sum(w_grad * nat_ref))) < 1e-12


def test_batched_training_speedups_over_unbatched():
    circuit3, _ = _make_hea(3, 1)
    ham3 = _make_ising_hamiltonian(3)

    class _UnbatchedVQD(VariationalQuantumDeflation):
        def _statevector(self, theta):
            return super()._statevector(theta)

    class _UnbatchedVQT(QuantumThermalizer):
        def _unitary(self, theta):
            return super()._unitary(theta)

    def _median_s(fn, repeats=3):
        fn()
        return statistics.median(
            [
                (lambda t0: (fn(), time.perf_counter() - t0)[1])(time.perf_counter())
                for _ in range(repeats)
            ]
        )

    t_vqd_fast = _median_s(
        lambda: VariationalQuantumDeflation(circuit3, ham3, num_states=2, seed=1).run(
            steps=15, lr=0.08, restarts=1
        )
    )
    t_vqd_slow = _median_s(
        lambda: _UnbatchedVQD(circuit3, ham3, num_states=2, seed=1).run(
            steps=15, lr=0.08, restarts=1
        )
    )
    assert t_vqd_slow / t_vqd_fast > 2.0

    t_vqt_fast = _median_s(
        lambda: QuantumThermalizer(circuit3, ham3, beta=1.5).prepare(steps=12, lr=0.2, seed=2)
    )
    t_vqt_slow = _median_s(
        lambda: _UnbatchedVQT(circuit3, ham3, beta=1.5).prepare(steps=12, lr=0.2, seed=2)
    )
    assert t_vqt_slow / t_vqt_fast > 2.0
