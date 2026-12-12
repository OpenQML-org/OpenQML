"""Correctness, numerical equivalence, and performance tests for NQS/VMC MinSR and vectorized kernels."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.sim.nqs_vmc import (
    ComplexRBMWavefunction,
    QuantumVMCSolver,
    exact_ground_state,
    hamiltonian_to_matrix,
    tfim_hamiltonian,
)


def _heisenberg_hamiltonian(num_qubits: int, *, periodic: bool = False) -> Hamiltonian:
    terms: list[PauliString] = []
    bonds = [(i, i + 1) for i in range(num_qubits - 1)]
    if periodic and num_qubits >= 3:
        bonds.append((num_qubits - 1, 0))
    for i, j in bonds:
        for pauli in ("X", "Y", "Z"):
            chars = ["I"] * num_qubits
            chars[i] = pauli
            chars[j] = pauli
            terms.append(PauliString("".join(chars), 1.0))
    return Hamiltonian(tuple(terms))


def _reference_local_energy(
    ham: Hamiltonian, wf: ComplexRBMWavefunction, spins: np.ndarray
) -> np.ndarray:
    """Direct reference E_loc(s) = sum_k h_k * psi(s'_k) / psi(s) via full log_psi evaluations."""
    s2d = np.atleast_2d(np.asarray(spins, dtype=np.float64))
    batch = s2d.shape[0]
    lp_base = np.asarray(wf.log_psi(s2d), dtype=np.complex128)
    e_loc = np.zeros(batch, dtype=np.complex128)

    for term in ham.terms:
        if term.coefficient == 0.0:
            continue
        me = np.full(batch, float(term.coefficient), dtype=np.complex128)
        flipped = s2d.copy()
        has_flip = False
        for q, p in enumerate(term.paulis):
            if p == "Z":
                me *= s2d[:, q]
            elif p == "Y":
                me *= (-1.0j) * s2d[:, q]
                flipped[:, q] *= -1.0
                has_flip = True
            elif p == "X":
                flipped[:, q] *= -1.0
                has_flip = True
        if has_flip:
            lp_flip = np.asarray(wf.log_psi(flipped), dtype=np.complex128)
            e_loc += me * np.exp(lp_flip - lp_base)
        else:
            e_loc += me
    return e_loc


def _reference_metropolis(
    wf: ComplexRBMWavefunction,
    *,
    num_samples: int,
    burn_in: int,
    num_chains: int,
    sweep_steps: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Reference Metropolis-Hastings sampler calling wf.log_psi on every proposal."""
    rng = np.random.default_rng(seed)
    n_qubits = wf.num_qubits
    spins = rng.choice(np.array([-1.0, 1.0]), size=(num_chains, n_qubits))
    log_psi_cur = np.asarray(wf.log_psi(spins), dtype=np.complex128)

    steps_per_chain = int(np.ceil(num_samples / num_chains))
    collected = np.empty((steps_per_chain, num_chains, n_qubits), dtype=np.float64)
    chain_idx = np.arange(num_chains)
    total_proposals = 0
    total_accepted = 0

    for step_idx in range(burn_in + steps_per_chain):
        for _ in range(sweep_steps):
            flip_sites = rng.integers(0, n_qubits, size=num_chains)
            proposed = spins.copy()
            proposed[chain_idx, flip_sites] *= -1.0
            log_psi_prop = np.asarray(wf.log_psi(proposed), dtype=np.complex128)
            log_ratio = 2.0 * (log_psi_prop.real - log_psi_cur.real)
            u = rng.random(num_chains)
            accept = (log_ratio >= 0.0) | (np.log(np.maximum(u, 1e-300)) < log_ratio)
            spins[accept] = proposed[accept]
            log_psi_cur[accept] = log_psi_prop[accept]
            total_proposals += num_chains
            total_accepted += int(np.sum(accept))
        if step_idx >= burn_in:
            collected[step_idx - burn_in] = spins

    return collected.reshape(-1, n_qubits)[:num_samples], float(
        total_accepted / max(1, total_proposals)
    )


def _median_ms(fn, *, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


# 1. Strict Lazy Imports


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    """Importing openqml and openqml.sim.nqs_vmc must never eagerly import torch/triton/jax/flax/optax."""
    code = (
        "import sys; "
        "import openqml, openqml.sim, openqml.sim.nqs_vmc; "
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpectedly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


# 2. Vectorized Local Energy Numerical Equivalence


@pytest.mark.parametrize("periodic", [False, True])
def test_local_energy_tfim_matches_reference(periodic: bool) -> None:
    rng = np.random.default_rng(101)
    ham = tfim_hamiltonian(10, j_coupling=1.25, h_field=0.75, periodic=periodic)
    wf = ComplexRBMWavefunction(10, alpha=2, init_scale=0.15, seed=11)
    solver = QuantumVMCSolver(ham, wf, sampler="metropolis", num_samples=64, seed=11)

    spins = rng.choice([-1.0, 1.0], size=(64, 10))
    got = solver.local_energy(spins)
    ref = _reference_local_energy(ham, wf, spins)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    # Single configuration parity
    got_single = solver.local_energy(spins[0])
    np.testing.assert_allclose(got_single, ref[0], rtol=1e-10, atol=1e-10)


def test_local_energy_heisenberg_merged_flips_matches_reference() -> None:
    rng = np.random.default_rng(202)
    ham = _heisenberg_hamiltonian(10, periodic=True)
    wf = ComplexRBMWavefunction(10, alpha=2, init_scale=0.12, seed=22)
    solver = QuantumVMCSolver(ham, wf, sampler="metropolis", num_samples=64, seed=22)

    spins = rng.choice([-1.0, 1.0], size=(64, 10))
    got = solver.local_energy(spins)
    ref = _reference_local_energy(ham, wf, spins)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)


def test_local_energy_general_mixed_paulis_matches_reference() -> None:
    """Verify constant, 1-body Z, 2-body ZZ, 3-body ZZZ, 1-flip Y/XZ, 2-flip XX/YY/XY/YX, and 3-flip XYZ."""
    rng = np.random.default_rng(303)
    ham = Hamiltonian(
        (
            PauliString("IIIII", 0.42),
            PauliString("ZIIII", -0.7),
            PauliString("IIZII", 0.3),
            PauliString("ZZIII", -1.1),
            PauliString("ZZZII", 0.55),
            PauliString("YIIII", 0.6),
            PauliString("XIZII", -0.4),
            PauliString("XXIII", 0.8),
            PauliString("YYIII", -0.5),
            PauliString("XYIII", 0.35),
            PauliString("YXIII", -0.25),
            PauliString("XYZIZ", 0.45),
            PauliString("YZXII", -0.3),
        )
    )
    wf = ComplexRBMWavefunction(5, alpha=3, init_scale=0.2, seed=33)
    solver = QuantumVMCSolver(ham, wf, sampler="exact", seed=33)

    spins = rng.choice([-1.0, 1.0], size=(32, 5))
    got = solver.local_energy(spins)
    ref = _reference_local_energy(ham, wf, spins)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    # Also check exact_energy against dense matrix
    e_exact, var_exact = solver.exact_energy()
    psi = wf.statevector()
    h_mat = hamiltonian_to_matrix(ham)
    h_psi = h_mat @ psi
    e_ref = float(np.vdot(psi, h_psi).real)
    var_ref = float(np.vdot(h_psi, h_psi).real - e_ref * e_ref)
    np.testing.assert_allclose(e_exact, e_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(var_exact, var_ref, rtol=1e-11, atol=1e-11)


# 3. Log-Derivatives & QGT/Force Exactness


def test_log_derivatives_matches_analytic_finite_diff() -> None:
    rng = np.random.default_rng(404)
    wf = ComplexRBMWavefunction(6, alpha=2, init_scale=0.2, seed=44)
    spins = rng.choice([-1.0, 1.0], size=(16, 6))
    o_mat = wf.log_derivatives(spins)
    assert o_mat.shape == (16, wf.num_parameters)

    eps = 1e-6
    base_params = wf.parameters.copy()
    fd = np.zeros_like(o_mat)
    for k in range(wf.num_parameters):
        p_plus = base_params.copy()
        p_minus = base_params.copy()
        p_plus[k] += eps
        p_minus[k] -= eps
        wf.set_parameters(p_plus)
        lp_plus = wf.log_psi(spins)
        wf.set_parameters(p_minus)
        lp_minus = wf.log_psi(spins)
        fd[:, k] = (lp_plus - lp_minus) / (2.0 * eps)
    wf.set_parameters(base_params)
    np.testing.assert_allclose(o_mat, fd, rtol=1e-7, atol=1e-7)


# 4. MinSR vs Primal SR Machine-Precision Equivalence


@pytest.mark.parametrize(
    ("num_qubits", "alpha", "num_samples", "diag_shift"),
    [
        (8, 4, 48, 1e-3),     # Overparameterized: P = 296 > Ns = 48
        (12, 4, 64, 1e-2),    # Overparameterized: P = 636 > Ns = 64
        (4, 1, 64, 1e-3),     # Underparameterized: P = 24 <= Ns = 64
        (6, 2, 84, 5e-4),     # Square boundary: P = 90 > Ns = 84
    ],
)
def test_minsr_matches_primal_sr_to_machine_precision(
    num_qubits: int, alpha: int, num_samples: int, diag_shift: float
) -> None:
    """Dual sample-space MinSR must match exact primal SR (S + lambda I)^{-1} F to machine precision."""
    rng = np.random.default_rng(500 + num_qubits)
    ham = _heisenberg_hamiltonian(num_qubits)
    wf = ComplexRBMWavefunction(num_qubits, alpha=alpha, init_scale=0.1, seed=55)
    solver = QuantumVMCSolver(
        ham,
        wf,
        optimizer="sr",
        sampler="metropolis",
        diag_shift=diag_shift,
        max_step_norm=None,
        seed=55,
    )
    spins = rng.choice([-1.0, 1.0], size=(num_samples, num_qubits))

    # Reference via explicit full QGT + force
    qgt, force, e_ref, var_ref = solver.compute_qgt_and_force(spins)
    assert np.allclose(qgt, qgt.conj().T, rtol=1e-13, atol=1e-13)
    delta_ref = solver._compute_update(qgt, force, diag_shift)

    # Explicit MinSR, explicit Primal, and Auto dispatch
    delta_minsr, e_m, v_m, g_m = solver.compute_sr_update(
        spins, diag_shift=diag_shift, sr_solver="minsr"
    )
    delta_primal, e_p, v_p, g_p = solver.compute_sr_update(
        spins, diag_shift=diag_shift, sr_solver="primal"
    )
    delta_auto, e_a, v_a, g_a = solver.compute_sr_update(
        spins, diag_shift=diag_shift, sr_solver="auto"
    )

    np.testing.assert_allclose(delta_minsr, delta_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(delta_primal, delta_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(delta_auto, delta_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose([e_m, e_p, e_a], e_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([v_m, v_p, v_a], var_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([g_m, g_p, g_a], np.linalg.norm(force), rtol=1e-12, atol=1e-12)


def test_minsr_matches_primal_with_nonuniform_weights_and_step_clipping() -> None:
    rng = np.random.default_rng(606)
    ham = tfim_hamiltonian(8, j_coupling=1.0, h_field=1.0)
    wf = ComplexRBMWavefunction(8, alpha=4, init_scale=0.1, seed=66)
    solver = QuantumVMCSolver(
        ham, wf, optimizer="sr", sampler="metropolis", diag_shift=1e-3, max_step_norm=0.25, seed=66
    )
    spins = rng.choice([-1.0, 1.0], size=(40, 8))
    weights = rng.uniform(0.1, 2.0, size=40)

    d_minsr, e_m, v_m, g_m = solver.compute_sr_update(spins, weights=weights, sr_solver="minsr")
    d_primal, e_p, v_p, g_p = solver.compute_sr_update(spins, weights=weights, sr_solver="primal")
    np.testing.assert_allclose(d_minsr, d_primal, rtol=1e-10, atol=1e-10)
    assert np.linalg.norm(d_minsr) <= 0.25 + 1e-12
    np.testing.assert_allclose(e_m, e_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_m, v_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_m, g_p, rtol=1e-12, atol=1e-12)


def test_minsr_exact_sampler_overparameterized_step_parity() -> None:
    """When sampler='exact' and P > 2^N, auto (MinSR) step matches primal SR step exactly."""
    ham = tfim_hamiltonian(4, j_coupling=1.0, h_field=1.0)
    wf_auto = ComplexRBMWavefunction(4, alpha=4, init_scale=0.1, seed=77)  # P = 84 > 2^4 = 16
    wf_primal = wf_auto.copy()

    solver_auto = QuantumVMCSolver(
        ham, wf_auto, optimizer="sr", sampler="exact", diag_shift=1e-3, sr_solver="auto"
    )
    solver_primal = QuantumVMCSolver(
        ham, wf_primal, optimizer="sr", sampler="exact", diag_shift=1e-3, sr_solver="primal"
    )

    out_auto = solver_auto.step()
    out_primal = solver_primal.step()
    for a_val, p_val in zip(out_auto[:4], out_primal[:4]):
        np.testing.assert_allclose(a_val, p_val, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(wf_auto.parameters, wf_primal.parameters, rtol=1e-10, atol=1e-10)


def test_sr_solver_validation() -> None:
    ham = tfim_hamiltonian(2)
    wf = ComplexRBMWavefunction(2, alpha=1, seed=0)
    with pytest.raises(ValidationError):
        QuantumVMCSolver(ham, wf, sr_solver="invalid")


# 5. Incremental Metropolis-Hastings Parity & Ground-State Convergence


def test_metropolis_incremental_exact_rng_parity() -> None:
    """Incremental Metropolis-Hastings matches full-log_psi reference with identical seed."""
    ham = tfim_hamiltonian(8, j_coupling=1.0, h_field=1.0)
    wf = ComplexRBMWavefunction(8, alpha=2, init_scale=0.15, seed=88)
    solver = QuantumVMCSolver(
        ham,
        wf,
        sampler="metropolis",
        num_samples=128,
        burn_in=15,
        num_chains=8,
        sweep_steps=8,
        seed=1234,
    )
    got_samples, got_acc = solver.sample_metropolis()
    ref_samples, ref_acc = _reference_metropolis(
        wf, num_samples=128, burn_in=15, num_chains=8, sweep_steps=8, seed=1234
    )
    np.testing.assert_array_equal(got_samples, ref_samples)
    np.testing.assert_allclose(got_acc, ref_acc, rtol=1e-12, atol=1e-12)


def test_vmc_solve_ground_state_convergence_exact_and_minsr() -> None:
    """End-to-end VMC solve with MinSR (P > 2^N) reaches exact TFIM ground state."""
    ham = tfim_hamiltonian(4, j_coupling=1.0, h_field=1.0)
    e0, _ = exact_ground_state(ham)
    wf = ComplexRBMWavefunction(4, alpha=3, init_scale=0.05, seed=99)  # P = 64 > 2^4 = 16
    solver = QuantumVMCSolver(
        ham,
        wf,
        optimizer="sr",
        sampler="exact",
        learning_rate=0.1,
        diag_shift=1e-2,
        sr_solver="auto",
    )
    report = solver.solve(num_steps=80, diag_shift_decay=0.98, exact_reference=True)
    assert report.exact_ground_energy is not None
    assert abs(report.energy - e0) < 1e-3
    assert report.ground_state_fidelity is not None and report.ground_state_fidelity > 0.999


# 6. Performance Benchmarks


def test_benchmark_minsr_outperforms_primal_overparameterized() -> None:
    """Verify MinSR achieves a substantial wall-clock speedup over Primal SR when P >> Ns."""
    rng = np.random.default_rng(707)
    ham = _heisenberg_hamiltonian(20)
    wf = ComplexRBMWavefunction(20, alpha=4, init_scale=0.05, seed=7)  # P = 1700
    solver = QuantumVMCSolver(
        ham, wf, optimizer="sr", sampler="metropolis", diag_shift=1e-3, seed=7
    )
    spins = rng.choice([-1.0, 1.0], size=(256, 20))

    d_minsr, _, _, _ = solver.compute_sr_update(spins, sr_solver="minsr")
    d_primal, _, _, _ = solver.compute_sr_update(spins, sr_solver="primal")
    np.testing.assert_allclose(d_minsr, d_primal, rtol=1e-10, atol=1e-10)

    t_minsr = _median_ms(
        lambda: solver.compute_sr_update(spins, sr_solver="minsr"), repeats=3, warmup=1
    )
    t_primal = _median_ms(
        lambda: solver.compute_sr_update(spins, sr_solver="primal"), repeats=3, warmup=1
    )
    assert t_minsr < t_primal, f"Expected MinSR ({t_minsr:.2f}ms) < Primal ({t_primal:.2f}ms)"


def test_benchmark_vectorized_local_energy_outperforms_reference() -> None:
    """Verify grouped vectorized local energy is significantly faster than term-by-term reference."""
    rng = np.random.default_rng(808)
    ham = _heisenberg_hamiltonian(16)
    wf = ComplexRBMWavefunction(16, alpha=2, init_scale=0.05, seed=42)
    solver = QuantumVMCSolver(ham, wf, sampler="metropolis", num_samples=256, seed=42)
    spins = rng.choice([-1.0, 1.0], size=(256, 16))

    e_opt = solver.local_energy(spins)
    e_ref = _reference_local_energy(ham, wf, spins)
    np.testing.assert_allclose(e_opt, e_ref, rtol=1e-10, atol=1e-10)

    t_opt = _median_ms(lambda: solver.local_energy(spins), repeats=5, warmup=1)
    t_ref = _median_ms(lambda: _reference_local_energy(ham, wf, spins), repeats=3, warmup=1)
    assert t_opt < t_ref, f"Expected vectorized ({t_opt:.2f}ms) < reference ({t_ref:.2f}ms)"
