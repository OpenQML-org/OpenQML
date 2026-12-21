"""Correctness equivalence and performance tests for openqml.qml.ebm."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml._math import logsumexp
from openqml.qml.ebm import (
    PauliTerm,
    QuantumBoltzmannMachine,
    _pauli_string_matrix,
    quantum_score_matching_loss,
)

# ---------------------------------------------------------------------------
# Reference implementations (textbook definitions for exact equivalence)
# ---------------------------------------------------------------------------

_PAULI_2X2 = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _ref_pauli_kron(pauli: str) -> np.ndarray:
    cur = np.array([[1.0]], dtype=np.complex128)
    for ch in pauli:
        cur = np.kron(cur, _PAULI_2X2[ch])
    return cur


def _ref_build_hamiltonian(qbm: QuantumBoltzmannMachine) -> np.ndarray:
    n = qbm.n_qubits
    dim = 1 << n
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n):
        z_i = _ref_pauli_kron("I" * i + "Z" + "I" * (n - 1 - i))
        x_i = _ref_pauli_kron("I" * i + "X" + "I" * (n - 1 - i))
        H -= qbm.b[i] * z_i
        if qbm.gamma[i] != 0.0:
            H -= qbm.gamma[i] * x_i
    for i in range(n):
        for j in range(i + 1, n):
            s = ["I"] * n
            s[i] = "Z"
            s[j] = "Z"
            H -= qbm.J[i, j] * _ref_pauli_kron("".join(s))
    for k, obs in enumerate(qbm.observables):
        H += qbm.w[k] * _ref_pauli_kron(obs.pauli)
    return 0.5 * (H + H.conj().T)


def _ref_fit_exact(
    qbm: QuantumBoltzmannMachine,
    data: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2_reg: float,
) -> tuple[list[float], dict[str, np.ndarray], np.ndarray, float]:
    """Reference Amin et al. (2018) Duhamel cross-entropy gradient training loop."""
    n = qbm.n_qubits
    n_vis_states = 1 << qbm.n_visible
    n_hid_states = 1 << qbm.n_hidden
    bit_weights = 1 << np.arange(qbm.n_visible - 1, -1, -1, dtype=np.int64)
    p_data = np.bincount(data @ bit_weights, minlength=n_vis_states).astype(np.float64) / float(
        data.shape[0]
    )
    active_vis = np.flatnonzero(p_data > 0.0)

    z_ops = [_ref_pauli_kron("I" * i + "Z" + "I" * (n - 1 - i)) for i in range(n)]
    x_ops = [_ref_pauli_kron("I" * i + "X" + "I" * (n - 1 - i)) for i in range(n)]
    zz_ops = []
    for i in range(n):
        for j in range(i + 1, n):
            s = ["I"] * n
            s[i] = "Z"
            s[j] = "Z"
            zz_ops.append((i, j, _ref_pauli_kron("".join(s))))
    custom_ops = [_ref_pauli_kron(o.pauli) for o in qbm.observables]

    b = qbm.b.copy()
    J = qbm.J.copy()
    gamma = qbm.gamma.copy()
    w = qbm.w.copy()
    beta = qbm.beta
    loss_history: list[float] = []

    def build_h() -> np.ndarray:
        H = np.zeros((1 << n, 1 << n), dtype=np.complex128)
        for i in range(n):
            H -= b[i] * z_ops[i]
            if gamma[i] != 0.0:
                H -= gamma[i] * x_ops[i]
        for i, j, zz in zz_ops:
            H -= J[i, j] * zz
        for k, op in enumerate(custom_ops):
            H += w[k] * op
        return 0.5 * (H + H.conj().T)

    for _ in range(epochs):
        eigvals, eigvecs = np.linalg.eigh(build_h())
        e_min = float(eigvals[0])
        shifted = -beta * (eigvals - e_min)
        log_sum = float(logsumexp(shifted))
        weights = np.exp(shifted - log_sum)
        rho_diag = np.sum((np.abs(eigvecs) ** 2) * weights[None, :], axis=1)
        probs = (
            rho_diag
            if qbm.n_hidden == 0
            else rho_diag.reshape(n_vis_states, n_hid_states).sum(axis=1)
        )
        probs = np.maximum(probs, 0.0)
        probs = probs / float(np.sum(probs))
        loss_history.append(
            float(-np.sum(p_data[active_vis] * np.log(np.maximum(probs[active_vis], 1e-15))))
        )

        exp_shifted = np.exp(-beta * (eigvals - e_min))
        denom = beta * (eigvals[None, :] - eigvals[:, None])
        near_deg = np.abs(denom) < 1e-8
        K = np.where(
            near_deg,
            exp_shifted[:, None] * (1.0 - 0.5 * denom),
            (exp_shifted[:, None] - exp_shifted[None, :]) / np.where(near_deg, 1.0, denom),
        )
        proj_eig = {}
        proj_den = {}
        for v_id in active_vis:
            sl = slice(int(v_id) * n_hid_states, (int(v_id) + 1) * n_hid_states)
            V_v = eigvecs[sl, :]
            P_v = V_v.conj().T @ V_v
            proj_eig[int(v_id)] = P_v
            proj_den[int(v_id)] = max(float(np.real(np.sum(np.diag(P_v) * exp_shifted))), 1e-30)

        def grad_for(H_prime: np.ndarray) -> float:
            Hp_eig = eigvecs.conj().T @ H_prime @ eigvecs
            model_exp = float(np.real(np.sum(np.diag(Hp_eig) * weights)))
            Hp_K = Hp_eig * K
            clamped_exp = 0.0
            for v_id in active_vis:
                num = float(np.real(np.sum(proj_eig[int(v_id)].T * Hp_K)))
                clamped_exp += float(p_data[v_id]) * (num / proj_den[int(v_id)])
            return beta * (clamped_exp - model_exp)

        grad_b = np.array([grad_for(-z_ops[i]) for i in range(n)], dtype=np.float64)
        grad_g = np.array([grad_for(-x_ops[i]) for i in range(n)], dtype=np.float64)
        grad_J = np.zeros_like(J)
        for i, j, zz in zz_ops:
            grad_J[i, j] = grad_for(-zz)
        grad_w = np.array([grad_for(op) for op in custom_ops], dtype=np.float64)

        if l2_reg > 0.0:
            grad_b += l2_reg * b
            grad_J += l2_reg * J
            grad_w += l2_reg * w

        total_norm = float(
            np.sqrt(np.sum(grad_b**2) + np.sum(grad_J**2) + np.sum(grad_g**2) + np.sum(grad_w**2))
        )
        scale = min(1.0, 5.0 / max(total_norm, 1e-12))
        b -= lr * scale * grad_b
        J -= lr * scale * grad_J
        gamma = np.maximum(0.0, gamma - lr * scale * grad_g)
        w -= lr * scale * grad_w

    eigvals, eigvecs = np.linalg.eigh(build_h())
    e_min = float(eigvals[0])
    shifted = -beta * (eigvals - e_min)
    log_sum = float(logsumexp(shifted))
    weights = np.exp(shifted - log_sum)
    log_Z = -beta * e_min + log_sum
    rho_diag = np.sum((np.abs(eigvecs) ** 2) * weights[None, :], axis=1)
    probs = (
        rho_diag if qbm.n_hidden == 0 else rho_diag.reshape(n_vis_states, n_hid_states).sum(axis=1)
    )
    probs = np.maximum(probs, 0.0)
    probs = probs / float(np.sum(probs))
    return loss_history, {"b": b, "J": J, "gamma": gamma, "w": w}, probs, -log_Z / beta


# ---------------------------------------------------------------------------
# 1. Strict Lazy Imports
# ---------------------------------------------------------------------------


def test_strict_lazy_imports_subprocess() -> None:
    """Importing openqml / openqml.qml / openqml.qml.ebm and running NumPy paths
    must never eagerly import heavy ML frameworks."""
    code = """
import sys
import numpy as np
import openqml
import openqml.qml
import openqml.qml.ebm as ebm

qbm = ebm.QuantumBoltzmannMachine(3, 1, seed=0, beta=1., transverse_field=.5, qite_steps=20, qite_samples=64)
qbm.build_hamiltonian()
qbm.exact_gibbs_state()
qbm.free_energy(np.array([[0, 1, 0], [1, 1, 1]]))
ebm.quantum_score_matching_loss(lambda z: 0.5 * np.sum(z * z, axis=-1), np.ones((4, 3)), seed=0)

forbidden = ("torch", "triton", "jax", "flax", "optax")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported forbidden modules: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Exact Equivalence Tests (< 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pauli",
    ["", "I", "X", "Y", "Z", "IXYZ", "YY", "YYY", "YYYY", "ZXIYIZ"],
)
def test_pauli_string_matrix_equivalence(pauli: str) -> None:
    got = _pauli_string_matrix(pauli)
    ref = _ref_pauli_kron(pauli)
    assert got.dtype == np.complex128
    np.testing.assert_allclose(got, ref, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize(
    "observables,transverse_field",
    [
        (None, 0.5),
        ([("ZZIIII", 0.3), ("IXIIZI", -0.2), ("IIYYII", 0.4)], 0.5),
        ([("IYIIII", 0.25), ("IXYZII", -0.15), ("ZZZZZZ", 0.1)], 0.35),
        ([("ZZIIII", -0.2), ("IIIZZZ", 0.5)], 0.0),
    ],
)
def test_hamiltonian_gibbs_and_free_energy_equivalence(
    observables: list[tuple[str, float]] | None,
    transverse_field: float,
) -> None:
    qbm = QuantumBoltzmannMachine(
        4,
        2,
        beta=1.7,
        observables=observables,
        transverse_field=transverse_field,
        seed=123,
        qite_steps=20,
        qite_samples=64,
    )
    H_got = qbm.build_hamiltonian()
    H_ref = _ref_build_hamiltonian(qbm)
    assert H_got.dtype == np.complex128
    np.testing.assert_allclose(H_got, H_ref, atol=1e-13, rtol=1e-13)

    eigvals, eigvecs, weights, log_Z = qbm.exact_gibbs_state()
    ref_vals, ref_vecs = np.linalg.eigh(H_ref)
    e_min = float(ref_vals[0])
    shifted = -qbm.beta * (ref_vals - e_min)
    ref_log_sum = float(logsumexp(shifted))
    ref_weights = np.exp(shifted - ref_log_sum)
    ref_log_Z = -qbm.beta * e_min + ref_log_sum

    np.testing.assert_allclose(eigvals, ref_vals, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(weights, ref_weights, atol=1e-12, rtol=1e-12)
    assert abs(log_Z - ref_log_Z) < 1e-12

    # Check reconstructed thermal density matrix rho = U diag(w) U^dag
    rho_got = (eigvecs * weights[None, :]) @ eigvecs.conj().T
    rho_ref = (ref_vecs * ref_weights[None, :]) @ ref_vecs.conj().T
    np.testing.assert_allclose(rho_got, rho_ref, atol=1e-12, rtol=1e-12)

    # Check free_energy for both 1D scalar and 2D batch
    v_batch = np.array([[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1], [1, 0, 1, 0]], dtype=np.int64)
    fe_got = qbm.free_energy(v_batch)
    ref_rho_diag = np.real(np.diag(rho_ref))
    ref_probs = ref_rho_diag.reshape(1 << 4, 1 << 2).sum(axis=1)
    ref_probs = ref_probs / np.sum(ref_probs)
    bit_w = 1 << np.arange(3, -1, -1, dtype=np.int64)
    fe_ref = -(ref_log_Z + np.log(np.maximum(ref_probs[v_batch @ bit_w], 1e-300))) / qbm.beta
    np.testing.assert_allclose(fe_got, fe_ref, atol=1e-12, rtol=1e-12)
    assert abs(float(qbm.free_energy(v_batch[1])) - float(fe_ref[1])) < 1e-12


def test_high_beta_logsumexp_stability() -> None:
    """Verify exact_gibbs_state and free_energy remain finite at stiff high beta."""
    qbm = QuantumBoltzmannMachine(
        4, 1, beta=60.0, transverse_field=0.4, seed=9, qite_steps=20, qite_samples=64
    )
    eigvals, eigvecs, weights, log_Z = qbm.exact_gibbs_state()
    assert np.all(np.isfinite(eigvals))
    assert np.all(np.isfinite(weights))
    assert np.isfinite(log_Z)
    assert abs(float(np.sum(weights)) - 1.0) < 1e-12
    fe = qbm.free_energy(np.array([[0, 1, 1, 0], [1, 0, 0, 1]]))
    assert np.all(np.isfinite(fe))


@pytest.mark.parametrize(
    "n_vis,n_hid,transverse_field,observables",
    [
        (3, 2, 0.5, None),
        (3, 2, 0.4, [PauliTerm("ZZIII", 0.2), PauliTerm("IIYYI", -0.15)]),
        (3, 1, 0.35, [PauliTerm("IYII", 0.2), PauliTerm("IXYZ", -0.1), PauliTerm("ZZZZ", 0.15)]),
        (3, 2, 0.0, [PauliTerm("ZIIZI", 0.25)]),
        (4, 0, 0.5, [PauliTerm("XYZI", -0.1)]),
    ],
)
def test_exact_duhamel_fit_equivalence(
    n_vis: int,
    n_hid: int,
    transverse_field: float,
    observables: list[PauliTerm] | None,
) -> None:
    """Multi-epoch fit() must match the textbook Duhamel reference to < 1e-12."""
    rng = np.random.default_rng(77)
    data = rng.integers(0, 2, size=(24, n_vis))
    qbm = QuantumBoltzmannMachine(
        n_vis,
        n_hid,
        beta=1.3,
        observables=observables,
        transverse_field=transverse_field,
        seed=42,
        qite_steps=20,
        qite_samples=64,
    )
    ref_losses, ref_params, ref_probs, ref_fe = _ref_fit_exact(
        qbm, data, epochs=6, lr=0.08, l2_reg=1e-3
    )
    res = qbm.fit(data, epochs=6, lr=0.08, l2_reg=1e-3)

    np.testing.assert_allclose(res.loss_history, ref_losses, atol=1e-12, rtol=1e-12)
    for key in ("b", "J", "gamma", "w"):
        np.testing.assert_allclose(res.final_params[key], ref_params[key], atol=1e-12, rtol=1e-12)
    assert res.exact_gibbs_probs is not None
    np.testing.assert_allclose(res.exact_gibbs_probs, ref_probs, atol=1e-12, rtol=1e-12)
    assert abs(res.free_energy - ref_fe) < 1e-12


def test_large_n_gibbs_exact_rng_equivalence_and_bipartite_stats() -> None:
    """Verify general dense-J Gibbs matches reference bit-for-bit and bipartite RBM
    block-Gibbs matches exact conditional hidden expectations."""
    # General dense-J unclamped + diagonal custom Pauli
    obs = [PauliTerm("ZZ" + "I" * 10, 0.2), PauliTerm("I" * 9 + "ZZZ", -0.15)]
    qbm = QuantumBoltzmannMachine(
        8,
        4,
        beta=1.2,
        observables=obs,
        transverse_field=0.3,
        seed=55,
        qite_steps=20,
        qite_samples=64,
    )
    qbm_ref = QuantumBoltzmannMachine(
        8,
        4,
        beta=1.2,
        observables=obs,
        transverse_field=0.3,
        seed=55,
        qite_steps=20,
        qite_samples=64,
    )

    got = qbm._sample_gibbs_spins(32, n_sweeps=5)

    # Reference sequential loop
    rng = qbm_ref.rng
    s = np.where(rng.integers(0, 2, size=(32, 12)) == 0, 1.0, -1.0)
    j_sym = qbm_ref.J + qbm_ref.J.T
    diag_terms = [(0.2, [0, 1]), (-0.15, [9, 10, 11])]
    for _ in range(5):
        for i in range(12):
            h_i = qbm_ref.b[i] + s @ j_sym[:, i]
            for coeff, z_sites in diag_terms:
                if i in z_sites:
                    prod = np.ones(32, dtype=np.float64)
                    for j in z_sites:
                        if j != i:
                            prod *= s[:, j]
                    h_i = h_i - coeff * prod
            g_i = float(qbm_ref.gamma[i])
            eff = np.hypot(h_i, g_i)
            mag_z = (h_i / eff) * np.tanh(qbm_ref.beta * eff)
            p_plus = np.clip(0.5 * (1.0 + mag_z), 0.0, 1.0)
            u = rng.random(size=32)
            s[:, i] = np.where(u < p_plus, 1.0, -1.0)
    np.testing.assert_array_equal(got, s)

    # Bipartite RBM clamped hidden conditional expectation check
    rbm = QuantumBoltzmannMachine(
        10, 6, beta=1.5, transverse_field=0.0, seed=101, qite_steps=20, qite_samples=64
    )
    rbm.J[:10, :10] = 0.0
    rbm.J[10:, 10:] = 0.0
    v_fixed = np.tile(np.array([1.0, -1.0] * 5), (4000, 1))
    s_clamped = rbm._sample_gibbs_spins(4000, n_sweeps=1, clamped_vis_spins=v_fixed)
    emp_h = np.mean(s_clamped[:, 10:], axis=0)
    exact_h = np.tanh(rbm.beta * (rbm.b[10:] + v_fixed[0] @ rbm.J[:10, 10:]))
    np.testing.assert_allclose(emp_h, exact_h, atol=0.05)


def test_quantum_score_matching_loss_equivalence() -> None:
    """Pure-NumPy DSM loss must match exact reference finite-difference formula to < 1e-12."""
    rng = np.random.default_rng(19)
    x = rng.normal(size=(16, 8))
    A = rng.normal(size=(8, 8)) * 0.2
    A = 0.5 * (A + A.T)

    def energy_fn(z: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum((z @ A) * z, axis=-1)

    got = quantum_score_matching_loss(energy_fn, x, sigma=0.15, n_noise=4, fd_eps=1e-5, seed=7)

    # Reference analytical score for E(z) = 0.5 z^T A z is grad_E(z) = z @ A
    r2 = np.random.default_rng(7)
    eps = r2.normal(0.0, 1.0, size=(16, 4, 8))
    x_tilde = (x[:, None, :] + 0.15 * eps).reshape(64, 8)
    grad_exact = x_tilde @ A
    target_score = -(eps.reshape(64, 8) / 0.15)
    ref_exact = float(0.5 * np.mean(np.sum((-grad_exact - target_score) ** 2, axis=-1)))
    assert abs(got - ref_exact) < 1e-10


# ---------------------------------------------------------------------------
# 3. Performance Smoke & Scaling Benchmarks
# ---------------------------------------------------------------------------


def test_perf_ebm_hot_paths_fast() -> None:
    """Verify optimized EBM hot paths complete well within fast budgets."""
    rng = np.random.default_rng(0)

    # 1. n=10 init + build_hamiltonian (previously >1 GB and several seconds)
    t0 = time.perf_counter()
    qbm10 = QuantumBoltzmannMachine(
        8, 2, transverse_field=0.0, seed=42, beta=1.0, qite_steps=20, qite_samples=64
    )
    fe10 = qbm10.free_energy(rng.integers(0, 2, size=(32, 8)))
    t_diag10 = time.perf_counter() - t0
    assert np.all(np.isfinite(fe10))
    assert t_diag10 < 1.0

    # 2. n=6 exact Duhamel training (5 epochs)
    data6 = rng.integers(0, 2, size=(32, 4))
    qbm6 = QuantumBoltzmannMachine(
        4,
        2,
        seed=7,
        observables=[("ZZIIII", 0.15), ("IIXYII", -0.05)],
        beta=1.0,
        transverse_field=0.5,
        qite_steps=20,
        qite_samples=64,
    )
    t0 = time.perf_counter()
    res6 = qbm6.fit(data6, epochs=5, lr=0.05, l2_reg=0.0001)
    t_fit6 = time.perf_counter() - t0
    assert len(res6.loss_history) == 5
    assert t_fit6 < 2.0

    # 3. Large-n bipartite RBM sampling (n=64, 256 samples, 20 sweeps)
    rbm64 = QuantumBoltzmannMachine(
        48, 16, seed=11, qite_steps=20, qite_samples=256, beta=1.0, transverse_field=0.5
    )
    rbm64.J[:48, :48] = 0.0
    rbm64.J[48:, 48:] = 0.0
    t0 = time.perf_counter()
    samples = rbm64.sample(256)
    t_rbm = time.perf_counter() - t0
    assert samples.shape == (256, 48)
    assert t_rbm < 1.0
