"""Correctness and performance tests for `openqml.qml.qco_solver`."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.autodiff.adjoint import adjoint_vjp
from openqml.qml.qco_solver import (
    _QUBO_DIAG_CACHE,
    DifferentiableQUBOLayer,
    QUBOInstance,
    QuantumNeuralCOSolver,
    _bitstrings_table,
    _build_ising_diagonal,
    _build_linear_diagonal,
    _build_qubo_diagonal,
    _qaoa_expectation_and_grad,
    _qaoa_statevector,
)
from openqml.sim import statevector


def _make_random_qubo(n: int, seed: int = 0) -> QUBOInstance:
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 1.0, size=(n, n))
    Q = 0.5 * (A + A.T)
    lin = rng.normal(0.0, 1.0, size=n)
    offset = float(rng.normal(0.0, 1.0))
    return QUBOInstance(Q=Q, linear=lin, offset=offset, name=f"rand_{n}_{seed}")


def _make_sparse_maxcut(n: int, seed: int = 0) -> QUBOInstance:
    rng = np.random.default_rng(seed)
    edges = [(i, (i + 1) % n, float(rng.uniform(0.5, 1.5))) for i in range(n)]
    if n >= 4:
        edges += [(i, (i + 2) % n, float(rng.uniform(0.2, 1.2))) for i in range(n)]
    return QUBOInstance.from_edges(n, edges, name=f"mc_{n}_{seed}")


class TestLazyImports:
    """Verify importing OpenQML QCO modules never eagerly imports heavy ML frameworks."""

    @pytest.mark.parametrize(
        "module_name",
        ["openqml", "openqml.qml", "openqml.qml.qco_solver"],
    )
    def test_no_eager_heavy_imports(self, module_name: str) -> None:
        forbidden = ("torch", "triton", "jax", "flax", "optax")
        code = (
            f"import sys, {module_name}\n"
            f"loaded = [m for m in {forbidden!r} if m in sys.modules]\n"
            f"assert not loaded, f'Eagerly imported: {{loaded}}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


class TestDiagonalBuilders:
    """Verify exact numerical equivalence of O(2^n) QUBO and Ising diagonal builders."""

    @pytest.mark.parametrize("n", [1, 2, 5, 8, 12])
    def test_qubo_diagonal_matches_bruteforce(self, n: int) -> None:
        inst = _make_random_qubo(n, seed=10 + n)
        X = _bitstrings_table(n)
        ref = np.asarray(inst.evaluate(X), dtype=np.float64)
        fast = _build_qubo_diagonal(inst.Q, inst.linear, inst.offset)
        cached = inst.all_energies()

        assert np.allclose(fast, ref, atol=1e-12, rtol=0.0)
        assert np.allclose(cached, ref, atol=1e-12, rtol=0.0)

    @pytest.mark.parametrize("n", [2, 6, 10])
    def test_ising_diagonal_matches_qubo_diagonal(self, n: int) -> None:
        inst = _make_random_qubo(n, seed=100 + n)
        h, J_edges, const = inst.to_ising()
        e_qubo = inst.all_energies()
        e_ising = _build_ising_diagonal(h, J_edges, const)
        assert np.allclose(e_ising, e_qubo, atol=1e-12, rtol=0.0)

    def test_linear_diagonal_and_zero_qubo(self) -> None:
        rng = np.random.default_rng(17)
        c = rng.normal(0.0, 1.0, size=8)
        X = _bitstrings_table(8)
        ref = X @ c + 2.5
        fast = _build_linear_diagonal(c, 2.5)
        assert np.allclose(fast, ref, atol=1e-12, rtol=0.0)

        zero_inst = QUBOInstance(Q=np.zeros((6, 6)), linear=np.zeros(6), offset=-3.25)
        e = zero_inst.all_energies()
        assert np.allclose(e, -3.25, atol=1e-14)

    def test_cache_isolation_and_mutation_safety(self) -> None:
        inst = _make_random_qubo(6, seed=99)
        e1 = inst.all_energies()
        e1_copy = e1.copy()
        e1[:] = 12345.0
        e2 = inst.all_energies()
        assert np.allclose(e2, e1_copy, atol=1e-14)

        inst.offset += 7.0
        e3 = inst.all_energies()
        assert np.allclose(e3, e1_copy + 7.0, atol=1e-12)


class TestMatrixFreeQAOA:
    """Verify matrix-free QAOA statevector and exact analytical adjoint gradients."""

    @pytest.mark.parametrize("n,p", [(1, 1), (4, 2), (8, 3), (10, 2)])
    def test_statevector_matches_ir_simulator(self, n: int, p: int) -> None:
        inst = _make_random_qubo(n, seed=200 + n * 10 + p)
        solver = QuantumNeuralCOSolver(
            n_layers=p, seed=42, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        circuit, active_names, _, scale = solver._build_qaoa_circuit(inst)
        gamma, beta = solver.predict_angles(inst)

        full_names = [f"gamma_{l}" for l in range(p)] + [f"beta_{l}" for l in range(p)]
        theta = np.concatenate([gamma, beta])
        bindings = {
            name: float(val)
            for name, val in zip(full_names, theta, strict=False)
            if name in active_names
        }
        sv_ref = statevector(circuit, bindings)

        _, _, const = inst.to_ising()
        phase_diag = (inst.all_energies() - const) / scale
        sv_fast = _qaoa_statevector(n, phase_diag, gamma, beta)

        assert np.isclose(np.linalg.norm(sv_fast), 1.0, atol=1e-12)
        assert np.allclose(sv_fast, sv_ref, atol=1e-12, rtol=0.0)

    def test_zero_and_pi_angles(self) -> None:
        inst = _make_sparse_maxcut(5, seed=3)
        solver = QuantumNeuralCOSolver(
            n_layers=2, seed=1, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        circuit, active_names, _, scale = solver._build_qaoa_circuit(inst)
        _, _, const = inst.to_ising()
        phase_diag = (inst.all_energies() - const) / scale

        for gamma, beta in [
            (np.array([0.0, 0.0]), np.array([0.0, 0.0])),
            (np.array([0.4, 0.0]), np.array([np.pi, 0.0])),
            (np.array([0.0, -0.5]), np.array([0.0, np.pi])),
        ]:
            full_names = ["gamma_0", "gamma_1", "beta_0", "beta_1"]
            theta = np.concatenate([gamma, beta])
            bindings = {
                name: float(val)
                for name, val in zip(full_names, theta, strict=False)
                if name in active_names
            }
            sv_ref = statevector(circuit, bindings)
            sv_fast = _qaoa_statevector(5, phase_diag, gamma, beta)
            assert np.allclose(sv_fast, sv_ref, atol=1e-12, rtol=0.0)

    @pytest.mark.parametrize("n,p,alpha", [(4, 2, 1.0), (4, 2, 0.25), (8, 3, 1.0), (8, 2, 0.3)])
    def test_adjoint_gradients_match_reference_vjp(self, n: int, p: int, alpha: float) -> None:
        inst = _make_random_qubo(n, seed=300 + n)
        solver = QuantumNeuralCOSolver(
            n_layers=p, seed=42, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        circuit, active_names, hamiltonian, _ = solver._build_qaoa_circuit(inst)
        gamma, beta = solver.predict_angles(inst)

        full_names = [f"gamma_{l}" for l in range(p)] + [f"beta_{l}" for l in range(p)]
        theta = np.concatenate([gamma, beta])
        bindings = {
            name: float(val)
            for name, val in zip(full_names, theta, strict=False)
            if name in active_names
        }
        sv_ref = statevector(circuit, bindings)
        probs_ref = np.abs(sv_ref) ** 2
        energies = inst.all_energies()
        exp_ref = float(np.dot(probs_ref, energies))

        if alpha >= 1.0 - 1e-12:
            cvar_ref = exp_ref
            obs = hamiltonian
        else:
            cvar_ref, obs = solver._cvar_value_and_hamiltonian(probs_ref, energies, alpha)

        grad_active = adjoint_vjp(
            circuit,
            (obs,),
            bindings,
            np.ones((1, 1), dtype=np.float64),
            parameters=active_names,
        )[0]
        name_to_idx = {name: i for i, name in enumerate(full_names)}
        grad_theta_ref = np.zeros(2 * p, dtype=np.float64)
        for idx_a, name in enumerate(active_names):
            grad_theta_ref[name_to_idx[name]] = float(grad_active[idx_a])

        _, phase_diag, order, e_sorted, _, _, _ = solver._get_instance_data(inst)
        cvar_fast, exp_fast, g_gamma, g_beta, probs_fast = _qaoa_expectation_and_grad(
            n, phase_diag, gamma, beta, energies, order, e_sorted, alpha
        )
        grad_theta_fast = np.concatenate([g_gamma, g_beta])

        assert np.isclose(exp_fast, exp_ref, atol=1e-12)
        assert np.isclose(cvar_fast, cvar_ref, atol=1e-12)
        assert np.allclose(probs_fast, probs_ref, atol=1e-12)
        assert np.allclose(grad_theta_fast, grad_theta_ref, atol=1e-10, rtol=0.0)

    def test_adjoint_gradients_match_finite_difference(self) -> None:
        inst = _make_sparse_maxcut(6, seed=11)
        solver = QuantumNeuralCOSolver(
            n_layers=2, seed=7, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        energies, phase_diag, order, e_sorted, _, _, _ = solver._get_instance_data(inst)
        gamma = np.array([0.42, 0.71], dtype=np.float64)
        beta = np.array([-0.33, -0.19], dtype=np.float64)

        _, _, g_gamma, g_beta, _ = _qaoa_expectation_and_grad(
            6, phase_diag, gamma, beta, energies, order, e_sorted, 1.0
        )
        eps = 1e-6
        for i in range(2):
            gp, gm = gamma.copy(), gamma.copy()
            gp[i] += eps
            gm[i] -= eps
            ep = float(np.dot(np.abs(_qaoa_statevector(6, phase_diag, gp, beta)) ** 2, energies))
            em = float(np.dot(np.abs(_qaoa_statevector(6, phase_diag, gm, beta)) ** 2, energies))
            assert np.isclose(g_gamma[i], (ep - em) / (2.0 * eps), atol=1e-6)

            bp, bm = beta.copy(), beta.copy()
            bp[i] += eps
            bm[i] -= eps
            ep = float(np.dot(np.abs(_qaoa_statevector(6, phase_diag, gamma, bp)) ** 2, energies))
            em = float(np.dot(np.abs(_qaoa_statevector(6, phase_diag, gamma, bm)) ** 2, energies))
            assert np.isclose(g_beta[i], (ep - em) / (2.0 * eps), atol=1e-6)

    def test_end_to_end_fit_amortized_and_solve(self) -> None:
        insts = [_make_sparse_maxcut(6, seed=50 + k) for k in range(4)]
        solver = QuantumNeuralCOSolver(
            n_layers=2, seed=42, lr=0.05, hidden_dim=32, cvar_alpha=0.25, grad_clip=5.0
        )
        report = solver.fit_amortized(insts, epochs=15, cvar_alpha=0.25)

        assert len(report.loss_history) == 15
        assert report.loss_history[-1] < report.loss_history[0]

        sol = solver.solve(insts[0], n_shots=256, seed=0)
        assert sol.best_bitstring is not None
        assert sol.exact_bitstring is not None
        assert sol.approximation_ratio is not None
        assert 0.0 <= sol.approximation_ratio <= 1.0 + 1e-12
        assert np.isclose(insts[0].evaluate(sol.best_bitstring), sol.best_energy, atol=1e-12)


class TestDifferentiableQUBOLayerEquivalence:
    """Verify bitwise DifferentiableQUBOLayer matches explicit table reference."""

    @pytest.mark.parametrize("n", [1, 4, 8, 10])
    def test_boltzmann_forward_jacobian_vjp_regret(self, n: int) -> None:
        rng = np.random.default_rng(400 + n)
        A = rng.normal(0.0, 0.5, size=(n, n))
        Q = 0.5 * (A + A.T)
        c_p = rng.normal(0.0, 1.0, size=n)
        c_t = rng.normal(0.0, 1.0, size=n)
        v = rng.normal(0.0, 1.0, size=n)
        tau = 0.6

        layer = DifferentiableQUBOLayer(Q=Q, temperature=tau, method="boltzmann")
        rep = layer.forward(c_p, offset=0.5)
        vjp_val = layer.vjp(c_p, v, offset=0.5)
        d_reg, s_reg, g_reg = layer.regret(c_p, c_t, offset=0.5)

        # Reference via explicit (2^n, n) bitstring table
        X = _bitstrings_table(n)
        quad = np.einsum("bi,ij,bj->b", X, Q, X)
        e_p = X @ c_p + quad + 0.5
        e_t = X @ c_t + quad + 0.5
        w = np.exp(np.clip(-(e_p - np.min(e_p)) / tau, -745.0, 0.0))
        probs_ref = w / np.sum(w)
        x_bar_ref = probs_ref @ X
        centered = X - x_bar_ref[None, :]
        cov_ref = (centered * probs_ref[:, None]).T @ centered
        jac_ref = np.where(cov_ref == 0.0, 0.0, -cov_ref / tau)

        e_opt = float(np.min(e_t))
        best_idx = int(np.argmin(e_p))
        d_reg_ref = float(e_t[best_idx]) - e_opt
        e_exp_t = float(np.dot(probs_ref, e_t))
        s_reg_ref = e_exp_t - e_opt
        g_reg_ref = -((centered * (probs_ref * (e_t - e_exp_t))[:, None]).sum(axis=0)) / tau

        assert rep.probabilities is not None
        assert rep.expected_solution is not None
        assert rep.jacobian is not None
        assert np.allclose(rep.probabilities, probs_ref, atol=1e-12)
        assert np.allclose(rep.expected_solution, x_bar_ref, atol=1e-12)
        assert np.allclose(rep.jacobian, jac_ref, atol=1e-12)
        assert np.allclose(vjp_val, jac_ref.T @ v, atol=1e-12)
        assert np.isclose(d_reg, d_reg_ref, atol=1e-12)
        assert np.isclose(s_reg, s_reg_ref, atol=1e-12)
        assert np.allclose(g_reg, g_reg_ref, atol=1e-12)

    def test_perturbed_forward_and_regret(self) -> None:
        rng = np.random.default_rng(77)
        Q = np.diag([1.0, 2.0, 1.5, 0.5])
        c_p = rng.normal(0.0, 1.0, size=4)
        c_t = rng.normal(0.0, 1.0, size=4)
        layer = DifferentiableQUBOLayer(
            Q=Q, temperature=0.5, method="perturbed", n_samples=128, seed=9
        )
        rep = layer.forward(c_p)
        d_reg, s_reg, g_reg = layer.regret(c_p, c_t)

        assert rep.best_bitstring is not None
        assert rep.expected_solution is not None
        assert rep.jacobian is not None
        assert d_reg >= -1e-12
        assert s_reg >= -1e-12
        assert g_reg.shape == (4,)
        assert np.all(np.isfinite(g_reg))


class TestPerformanceBenchmarks:
    """Verify fast execution on medium-to-large QUBO/QAOA sizes (n=12, 14, 16)."""

    @pytest.mark.parametrize("n", [12, 14, 16])
    def test_diagonal_and_qaoa_performance(self, n: int) -> None:
        inst = _make_sparse_maxcut(n, seed=500 + n)
        _QUBO_DIAG_CACHE.clear()

        t0 = time.perf_counter()
        energies = inst.all_energies()
        t_diag = time.perf_counter() - t0
        assert energies.shape == (1 << n,)
        assert t_diag < 0.5

        solver = QuantumNeuralCOSolver(
            n_layers=2, seed=42, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        t1 = time.perf_counter()
        rep = solver.solve(inst, n_shots=256, seed=7)
        t_solve = time.perf_counter() - t1
        assert rep.probabilities is not None
        assert np.isclose(np.sum(rep.probabilities), 1.0, atol=1e-12)
        assert t_solve < 1.0

        t2 = time.perf_counter()
        cvar_val, exp_e, grads = solver._instance_loss_and_grad(inst, 0.25)
        t_grad = time.perf_counter() - t2
        assert np.isfinite(cvar_val) and np.isfinite(exp_e)
        assert all(np.all(np.isfinite(g)) for g in grads)
        assert t_grad < 2.0
