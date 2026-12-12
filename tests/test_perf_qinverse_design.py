"""Correctness, accuracy, and performance tests for quantum inverse design and GRAPE."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
from scipy.linalg import expm, expm_frechet

from openqml.errors import ValidationError
from openqml.ir.core import CircuitBuilder
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.ir.qinverse_design import (
    GRAPEOptimizer,
    InverseCircuitDesigner,
    QuantumHamiltonianDiscovery,
    _apply_pauli_string,
    _pauli_expectation_batch,
    _pauli_string_matrix,
    batched_frechet_derivatives,
    batched_unitary_propagators,
)

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
_CNOT = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.complex128,
)


def _random_hermitian_batch(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    raw = rng.normal(size=(count, dim, dim)) + 1.0j * rng.normal(size=(count, dim, dim))
    return 0.5 * (raw + raw.conj().swapaxes(-1, -2))


def _reference_grape_eval_expm_frechet(
    h0: np.ndarray,
    hc: list[np.ndarray],
    pulses: np.ndarray,
    dt: float,
    *,
    target_unitary: np.ndarray | None = None,
    initial_state: np.ndarray | None = None,
    target_state: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact reference GRAPE evaluation using scipy.linalg.expm_frechet per slice."""
    t_cnt, m_cnt = pulses.shape
    d = h0.shape[0]
    us: list[np.ndarray] = []
    dus: list[list[np.ndarray]] = []
    for k in range(t_cnt):
        hk = h0.copy()
        for m in range(m_cnt):
            hk = hk + pulses[k, m] * hc[m]
        a = -1.0j * dt * hk
        uk = expm(a)
        us.append(uk)
        du_k: list[np.ndarray] = []
        for m in range(m_cnt):
            _, du_km = expm_frechet(a, -1.0j * dt * hc[m])
            du_k.append(du_km)
        dus.append(du_k)

    grad = np.zeros_like(pulses, dtype=np.float64)
    if target_unitary is not None:
        x_list = [np.eye(d, dtype=np.complex128)]
        for k in range(t_cnt):
            x_list.append(us[k] @ x_list[-1])
        p_list: list[np.ndarray | None] = [None] * (t_cnt + 1)
        p_list[t_cnt] = target_unitary
        for k in range(t_cnt - 1, 0, -1):
            p_next = p_list[k + 1]
            assert p_next is not None
            p_list[k] = us[k].conj().T @ p_next
        g = complex(np.vdot(target_unitary, x_list[t_cnt]))
        fid = float(abs(g) ** 2 / (d * d))
        for k in range(t_cnt):
            p_next = p_list[k + 1]
            assert p_next is not None
            for m in range(m_cnt):
                dg = complex(np.trace(p_next.conj().T @ dus[k][m] @ x_list[k]))
                grad[k, m] = (2.0 / (d * d)) * float(np.real(np.conj(g) * dg))
        return fid, grad

    assert initial_state is not None and target_state is not None
    x_states = [initial_state]
    for k in range(t_cnt):
        x_states.append(us[k] @ x_states[-1])
    p_states: list[np.ndarray | None] = [None] * (t_cnt + 1)
    p_states[t_cnt] = target_state
    for k in range(t_cnt - 1, 0, -1):
        p_next = p_states[k + 1]
        assert p_next is not None
        p_states[k] = us[k].conj().T @ p_next
    g = complex(np.vdot(target_state, x_states[t_cnt]))
    fid = float(abs(g) ** 2)
    for k in range(t_cnt):
        p_next = p_states[k + 1]
        assert p_next is not None
        for m in range(m_cnt):
            dg = complex(np.vdot(p_next, dus[k][m] @ x_states[k]))
            grad[k, m] = 2.0 * float(np.real(np.conj(g) * dg))
    return fid, grad


# 1. Lazy import discipline


def test_lazy_imports_no_heavy_frameworks() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.ir, openqml.ir.qinverse_design; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax', 'scipy') if m in sys.modules]; "
        "assert not bad, f'Unexpectedly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# 2. Batched propagators & exact analytical Frechet derivatives


@pytest.mark.parametrize("dim", [2, 4, 8])
def test_batched_unitary_propagators_matches_scipy_expm(dim: int) -> None:
    rng = np.random.default_rng(100 + dim)
    h_batch = _random_hermitian_batch(rng, 24, dim)
    # Include edge cases: zero matrix, scalar shift, tiny norm, large norm, degenerate eigenvalues
    h_batch[0] = np.zeros((dim, dim), dtype=np.complex128)
    h_batch[1] = 0.75 * np.eye(dim, dtype=np.complex128)
    h_batch[2] = 1e-8 * h_batch[2]
    h_batch[3] = 1e-4 * h_batch[3]
    h_batch[4] = 50.0 * h_batch[4]
    diag = np.zeros(dim, dtype=np.complex128)
    diag[0] = diag[1] = 1.25
    h_batch[5] = np.diag(diag)

    dt = 0.17
    u_fast = batched_unitary_propagators(h_batch, dt)
    u_ref = np.stack([expm(-1.0j * dt * hk) for hk in h_batch], axis=0)

    max_err = float(np.max(np.abs(u_fast - u_ref)))
    assert max_err < 1e-12


@pytest.mark.parametrize("dim", [2, 4, 8])
def test_batched_frechet_derivatives_matches_scipy_expm_frechet(dim: int) -> None:
    rng = np.random.default_rng(200 + dim)
    h_batch = _random_hermitian_batch(rng, 16, dim)
    h_batch[0] = np.zeros((dim, dim), dtype=np.complex128)
    h_batch[1] = 0.4 * np.eye(dim, dtype=np.complex128)
    h_batch[2] = 1e-7 * h_batch[2]
    h_batch[3] = 1e-4 * h_batch[3]
    # Degenerate spectrum for multi-qubit Daleckii-Krein stability
    if dim >= 4:
        eigs = np.array([1.0, 1.0, -0.5, -0.5] + [0.25] * (dim - 4), dtype=np.float64)
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim)))
        h_batch[4] = q @ np.diag(eigs) @ q.conj().T

    hc = _random_hermitian_batch(rng, 3, dim)
    dt = 0.21
    u_fast, du_fast = batched_frechet_derivatives(h_batch, hc, dt)

    max_u_err = 0.0
    max_du_err = 0.0
    for k in range(h_batch.shape[0]):
        a = -1.0j * dt * h_batch[k]
        for m in range(hc.shape[0]):
            u_ref, du_ref = expm_frechet(a, -1.0j * dt * hc[m])
            max_u_err = max(max_u_err, float(np.max(np.abs(u_fast[k] - u_ref))))
            max_du_err = max(max_du_err, float(np.max(np.abs(du_fast[k, m] - du_ref))))

    assert max_u_err < 1e-12
    assert max_du_err < 1e-11


# 3. GRAPE fidelity, analytical gradient, and optimization convergence


def test_grape_1q_unitary_and_state_exact_gradient_equivalence() -> None:
    rng = np.random.default_rng(301)
    h0 = 0.5 * _Z + 0.15 * _I2
    hc = [_X, _Y, 0.3 * _Z + 0.2 * _I2]
    pulses = rng.normal(scale=0.7, size=(16, 3))
    dt = 1.6 / 16

    # Unitary mode
    opt_u = GRAPEOptimizer(h0, hc, num_steps=16, total_time=1.6, target_unitary=_H_GATE)
    fid_fast, grad_fast = opt_u.evaluate_fidelity_and_gradient(pulses)
    fid_ref, grad_ref = _reference_grape_eval_expm_frechet(
        h0, hc, pulses, dt, target_unitary=_H_GATE
    )
    assert abs(fid_fast - fid_ref) < 1e-13
    assert float(np.max(np.abs(grad_fast - grad_ref))) < 1e-12

    # State-transfer mode
    psi0 = np.array([1.0, 0.0], dtype=np.complex128)
    psi_t = np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0)
    opt_s = GRAPEOptimizer(
        h0, hc, num_steps=16, total_time=1.6, initial_state=psi0, target_state=psi_t
    )
    fid_s_fast, grad_s_fast = opt_s.evaluate_fidelity_and_gradient(pulses)
    fid_s_ref, grad_s_ref = _reference_grape_eval_expm_frechet(
        h0, hc, pulses, dt, initial_state=psi0, target_state=psi_t
    )
    assert abs(fid_s_fast - fid_s_ref) < 1e-13
    assert float(np.max(np.abs(grad_s_fast - grad_s_ref))) < 1e-12


def test_grape_2q_unitary_and_state_exact_gradient_equivalence() -> None:
    rng = np.random.default_rng(302)
    h0 = 0.5 * np.kron(_Z, _Z) + 0.1 * np.kron(_Z, _I2)
    hc = [np.kron(_X, _I2), np.kron(_Y, _I2), np.kron(_I2, _X), np.kron(_I2, _Y)]
    pulses = rng.normal(scale=0.6, size=(12, 4))
    dt = 2.4 / 12

    # Unitary mode
    opt_u = GRAPEOptimizer(h0, hc, num_steps=12, total_time=2.4, target_unitary=_CNOT)
    fid_fast, grad_fast = opt_u.evaluate_fidelity_and_gradient(pulses)
    fid_ref, grad_ref = _reference_grape_eval_expm_frechet(
        h0, hc, pulses, dt, target_unitary=_CNOT
    )
    assert abs(fid_fast - fid_ref) < 1e-13
    assert float(np.max(np.abs(grad_fast - grad_ref))) < 1e-12

    # State-transfer mode (|00> -> Bell state)
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    psi_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    opt_s = GRAPEOptimizer(
        h0, hc, num_steps=12, total_time=2.4, initial_state=psi0, target_state=psi_bell
    )
    fid_s_fast, grad_s_fast = opt_s.evaluate_fidelity_and_gradient(pulses)
    fid_s_ref, grad_s_ref = _reference_grape_eval_expm_frechet(
        h0, hc, pulses, dt, initial_state=psi0, target_state=psi_bell
    )
    assert abs(fid_s_fast - fid_s_ref) < 1e-13
    assert float(np.max(np.abs(grad_s_fast - grad_s_ref))) < 1e-12


def test_grape_regularized_objective_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(303)
    h0 = Hamiltonian((PauliString("ZZ", 0.5),))
    hc = [
        Hamiltonian((PauliString("XI", 1.0),)),
        Hamiltonian((PauliString("YI", 1.0),)),
        Hamiltonian((PauliString("IX", 1.0),)),
        Hamiltonian((PauliString("IY", 1.0),)),
    ]
    opt = GRAPEOptimizer(
        h0,
        hc,
        num_steps=8,
        total_time=1.6,
        target_unitary=_CNOT,
        l2_reg=0.05,
        smoothness_reg=0.02,
    )
    x = rng.normal(scale=0.5, size=8 * 4)
    _, grad_ana = opt._objective_and_grad(x)
    eps = 1e-7
    grad_fd = np.zeros_like(x)
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        lp, _ = opt._objective_and_grad(xp)
        lm, _ = opt._objective_and_grad(xm)
        grad_fd[i] = (lp - lm) / (2.0 * eps)
    assert float(np.max(np.abs(grad_ana - grad_fd))) < 1e-8


def test_grape_end_to_end_1q_and_2q_gate_and_state_synthesis() -> None:
    # 1q Hadamard synthesis with amplitude bounds
    opt_1q = GRAPEOptimizer(
        0.5 * _Z,
        [_X, _Y],
        num_steps=40,
        total_time=2.5,
        target_unitary=_H_GATE,
        amplitude_bounds=(-4.0, 4.0),
    )
    res_1q = opt_1q.optimize(target_fidelity=1.0 - 1e-10, max_iter=100, seed=11)
    assert res_1q.fidelity > 1.0 - 1e-9
    assert res_1q.converged
    assert np.all(res_1q.pulses >= -4.0 - 1e-12) and np.all(res_1q.pulses <= 4.0 + 1e-12)

    # 2q CNOT synthesis
    h0_2q = 0.5 * np.kron(_Z, _Z)
    hc_2q = [np.kron(_X, _I2), np.kron(_Y, _I2), np.kron(_I2, _X), np.kron(_I2, _Y)]
    opt_2q = GRAPEOptimizer(
        h0_2q,
        hc_2q,
        num_steps=50,
        total_time=4.0,
        target_unitary=_CNOT,
    )
    res_2q = opt_2q.optimize(target_fidelity=1.0 - 1e-8, max_iter=200, seed=7)
    assert res_2q.fidelity > 1.0 - 1e-7
    assert res_2q.final_state is None

    # 2q Bell state transfer
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    psi_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    opt_bell = GRAPEOptimizer(
        h0_2q,
        hc_2q,
        num_steps=30,
        total_time=3.0,
        initial_state=psi0,
        target_state=psi_bell,
    )
    res_bell = opt_bell.optimize(target_fidelity=1.0 - 1e-9, max_iter=150, seed=5)
    assert res_bell.fidelity > 1.0 - 1e-8
    assert res_bell.final_state is not None
    assert abs(np.vdot(psi_bell, res_bell.final_state)) ** 2 > 1.0 - 1e-8


def test_grape_validation_errors() -> None:
    with pytest.raises(ValidationError):
        GRAPEOptimizer(_Z, [_X], num_steps=10, total_time=1.0)
    with pytest.raises(ValidationError):
        GRAPEOptimizer(
            _Z,
            [_X],
            num_steps=10,
            total_time=1.0,
            target_unitary=_H_GATE,
            initial_state=np.array([1.0, 0.0]),
            target_state=np.array([0.0, 1.0]),
        )
    with pytest.raises(ValidationError):
        GRAPEOptimizer(np.array([[1.0, 1.0], [0.0, 1.0]]), [_X], num_steps=10, total_time=1.0, target_unitary=_H_GATE)
    with pytest.raises(ValidationError):
        GRAPEOptimizer(_Z, [_X], num_steps=10, total_time=1.0, target_unitary=2.0 * _I2)
    with pytest.raises(ValidationError):
        GRAPEOptimizer(_Z, [_X], num_steps=10, total_time=1.0, target_unitary=_H_GATE, amplitude_bounds=(2.0, -2.0))


# 4. Ehrenfest QuantumHamiltonianDiscovery & InverseCircuitDesigner correctness


def test_pauli_action_and_expectation_exact_equivalence() -> None:
    rng = np.random.default_rng(401)
    for nq, words in [
        (1, ["I", "X", "Y", "Z"]),
        (2, ["II", "ZI", "ZZ", "XI", "YY", "XY", "YZ", "ZX"]),
        (3, ["ZZZ", "XYI", "YYZ", "IXY", "YZY", "XXX"]),
    ]:
        dim = 1 << nq
        raw = rng.normal(size=(15, dim)) + 1.0j * rng.normal(size=(15, dim))
        states = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        for word in words:
            p_mat = _pauli_string_matrix(word)
            applied_fast = _apply_pauli_string(states, word)
            applied_ref = states @ p_mat.T
            assert float(np.max(np.abs(applied_fast - applied_ref))) < 1e-14

            exp_fast = _pauli_expectation_batch(states, word)
            exp_ref = np.einsum("si,ij,sj->s", states.conj(), p_mat, states).real
            assert float(np.max(np.abs(exp_fast - exp_ref))) < 1e-14


def test_qhd_matrix_and_pauli_observables_exact_recovery() -> None:
    h_true = {"ZII": 0.7, "IZI": -0.4, "ZZI": 0.5, "IXX": -0.3}
    qhd = QuantumHamiltonianDiscovery(3, max_weight=2)
    probes = qhd.default_probe_states(3, num_states=8, seed=42)
    times = np.linspace(0.0, 1.0, 35)
    traj = qhd.simulate_blackbox_trajectories(h_true, probes, times)

    for slv in ("ista_lsq", "lstsq"):
        disc = qhd.discover_from_trajectories(traj, times, solver=slv)
        assert disc.max_error_against(h_true) < 1e-4

    # Verify matrix observable path matches Pauli string path identically
    obs_words = ["XII", "YII", "ZII", "XXI", "IYY"]
    obs_mats = [_pauli_string_matrix(w) for w in obs_words]
    dm_pauli = qhd.build_design_matrix(probes, observables=obs_words)
    dm_mat = qhd.build_design_matrix(probes, observables=obs_mats)
    assert float(np.max(np.abs(dm_pauli - dm_mat))) < 1e-13


def test_inverse_circuit_designer_1q_and_3q_convergence() -> None:
    designer = InverseCircuitDesigner()

    # 1q exact SU(2) evolution check
    h_1q = {"X": 0.6, "Y": -0.3, "Z": 0.45}
    psi0_1q = np.array([0.6, 0.8j], dtype=np.complex128)
    rep_1q = designer.design(h_1q, 1.1, initial_state=psi0_1q, step_schedule=[1, 2, 4, 8])
    assert rep_1q.fidelity > 0.9999
    assert rep_1q.is_monotonic

    # 3q with circuit initial state
    cb = CircuitBuilder(3)
    cb.h(0)
    cb.cx(0, 1)
    cb.ry(0.4, 2)
    prep = cb.build()
    h_3q = {"ZII": 0.7, "ZZI": 0.5, "IXX": -0.3}
    rep_3q = designer.design(h_3q, 0.9, initial_state=prep, step_schedule=[1, 2, 4, 8])
    assert rep_3q.fidelity > 0.999
    assert rep_3q.is_monotonic


# 5. Performance benchmarks


def _median_ms(fn, repeats: int = 5) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def test_perf_1q_rodrigues_propagators_speedup_over_expm_loop() -> None:
    rng = np.random.default_rng(501)
    h_batch = _random_hermitian_batch(rng, 200, 2)
    dt = 0.01

    t_ref = _median_ms(lambda: [expm(-1.0j * dt * hk) for hk in h_batch], repeats=5)
    t_fast = _median_ms(lambda: batched_unitary_propagators(h_batch, dt), repeats=5)
    speedup = t_ref / t_fast
    assert speedup > 15.0, f"Expected >15x speedup on 1q T=200 propagators, got {speedup:.1f}x"


def test_perf_grape_1q_and_2q_speedup_over_reference() -> None:
    rng = np.random.default_rng(502)

    # 1q T=100
    pulses_1q = rng.normal(scale=0.5, size=(100, 2))
    opt_1q = GRAPEOptimizer(0.5 * _Z, [_X, _Y], num_steps=100, total_time=1.0, target_unitary=_H_GATE)
    t_ref_1q = _median_ms(
        lambda: _reference_grape_eval_expm_frechet(
            0.5 * _Z, [_X, _Y], pulses_1q, 0.01, target_unitary=_H_GATE
        ),
        repeats=3,
    )
    t_fast_1q = _median_ms(lambda: opt_1q.evaluate_fidelity_and_gradient(pulses_1q), repeats=5)
    assert t_ref_1q / t_fast_1q > 15.0

    # 2q T=100
    h0_2q = 0.5 * np.kron(_Z, _Z)
    hc_2q = [np.kron(_X, _I2), np.kron(_Y, _I2), np.kron(_I2, _X), np.kron(_I2, _Y)]
    pulses_2q = rng.normal(scale=0.5, size=(100, 4))
    opt_2q = GRAPEOptimizer(h0_2q, hc_2q, num_steps=100, total_time=2.0, target_unitary=_CNOT)
    t_ref_2q = _median_ms(
        lambda: _reference_grape_eval_expm_frechet(
            h0_2q, hc_2q, pulses_2q, 0.02, target_unitary=_CNOT
        ),
        repeats=3,
    )
    t_fast_2q = _median_ms(lambda: opt_2q.evaluate_fidelity_and_gradient(pulses_2q), repeats=5)
    assert t_ref_2q / t_fast_2q > 10.0
