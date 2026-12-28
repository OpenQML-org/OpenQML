"""Correctness and performance tests for openqml.qml.expressibility."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit, Parameter
from openqml.qml import expressibility as expr_mod
from openqml.qml.expressibility import (
    EffectiveDimensionReport,
    ExpressibilityReport,
    expressibility_kl,
    haar_fidelity_bin_probs,
    meyer_wallach_entanglement,
    meyer_wallach_entanglement_batch,
    mps_meyer_wallach_entanglement,
    pairwise_fidelity_matrix,
    quantum_effective_dimension,
)
from openqml.sim.dense import statevector


def _build_entangling_ansatz(num_qubits: int, layers: int = 2) -> Circuit:
    c = Circuit(num_qubits)
    for layer in range(layers):
        for q in range(num_qubits):
            c = c.ry(Parameter(f"ry_{layer}_{q}"), q).rz(Parameter(f"rz_{layer}_{q}"), q)
        for q in range(num_qubits - 1):
            c = c.cx(q, q + 1)
        if num_qubits > 2:
            c = c.cx(num_qubits - 1, 0)
    return c


def _reference_meyer_wallach(state: np.ndarray) -> float:
    psi = np.asarray(state, dtype=np.complex128).reshape(-1)
    dim = psi.size
    n_qubits = dim.bit_length() - 1
    if n_qubits == 1:
        return 0.0
    psi = psi / np.linalg.norm(psi)
    tensor = psi.reshape((2,) * n_qubits)
    purity_sum = 0.0
    for k in range(n_qubits):
        mat = np.moveaxis(tensor, k, 0).reshape(2, -1)
        rho_k = mat @ mat.conj().T
        purity_sum += float(np.real(np.sum(rho_k * rho_k.T)))
    return float(np.clip(2.0 * (1.0 - purity_sum / float(n_qubits)), 0.0, 1.0))


def _reference_expressibility_kl(
    circuit: Circuit, *, num_pairs: int, num_bins: int, seed: int
) -> ExpressibilityReport:
    n_qubits = int(circuit.num_qubits)
    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    rng = np.random.default_rng(int(seed))
    fidelities = np.empty(num_pairs, dtype=np.float64)
    mw_values = np.empty(2 * num_pairs, dtype=np.float64)

    for i in range(num_pairs):
        th1 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
        th2 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
        b1 = {name: float(v) for name, v in zip(param_names, th1, strict=False)}
        b2 = {name: float(v) for name, v in zip(param_names, th2, strict=False)}
        psi1 = np.asarray(
            statevector(circuit.bind(b1), backend="numpy"), dtype=np.complex128
        ).reshape(-1)
        psi2 = np.asarray(
            statevector(circuit.bind(b2), backend="numpy"), dtype=np.complex128
        ).reshape(-1)
        ov = complex(np.vdot(psi1, psi2))
        fidelities[i] = float(np.clip(ov.real * ov.real + ov.imag * ov.imag, 0.0, 1.0))
        mw_values[2 * i] = _reference_meyer_wallach(psi1)
        mw_values[2 * i + 1] = _reference_meyer_wallach(psi2)

    counts, _ = np.histogram(fidelities, bins=num_bins, range=(0.0, 1.0))
    p_pqc = counts.astype(np.float64) / float(num_pairs)
    p_haar = haar_fidelity_bin_probs(n_qubits, num_bins=num_bins)
    mask = p_pqc > 0.0
    kl = max(
        0.0, float(np.sum(p_pqc[mask] * np.log(p_pqc[mask] / np.maximum(p_haar[mask], 1e-300))))
    )
    d = float(1 << n_qubits)
    haar_fp = 2.0 / (d * (d + 1.0))
    emp_fp = float(np.mean(fidelities**2))
    return ExpressibilityReport(
        num_qubits=n_qubits,
        num_params=n_params,
        num_pairs=num_pairs,
        kl_divergence=kl,
        mean_meyer_wallach=float(np.mean(mw_values)),
        std_meyer_wallach=float(np.std(mw_values)),
        frame_potential=emp_fp,
        haar_frame_potential=haar_fp,
        frame_potential_gap=emp_fp - haar_fp,
        backend="dense",
    )


def _reference_quantum_effective_dimension(
    circuit: Circuit,
    *,
    dataset_sizes: tuple[int, ...] = (100, 1000, 10000),
    num_samples: int = 8,
    gamma: float = 1.0,
    seed: int = 0,
    rank_tol: float = 1e-8,
    fd_eps: float = 1e-5,
) -> EffectiveDimensionReport:
    n_qubits = int(circuit.num_qubits)
    param_names = tuple(circuit.parameters)
    d_params = len(param_names)
    dim = 1 << n_qubits
    inv_2eps = 0.5 / float(fd_eps)
    rng = np.random.default_rng(int(seed))

    qfi_mats: list[np.ndarray] = []
    ranks: list[int] = []
    traces: list[float] = []
    for _ in range(num_samples):
        th = rng.uniform(0.0, 2.0 * math.pi, size=d_params)
        bind = {name: float(v) for name, v in zip(param_names, th, strict=False)}
        psi = np.asarray(
            statevector(circuit.bind(bind), backend="numpy"), dtype=np.complex128
        ).reshape(dim)
        dpsi = np.empty((d_params, dim), dtype=np.complex128)
        for j, name in enumerate(param_names):
            bp = dict(bind)
            bm = dict(bind)
            bp[name] = float(th[j] + fd_eps)
            bm[name] = float(th[j] - fd_eps)
            sv_p = np.asarray(
                statevector(circuit.bind(bp), backend="numpy"), dtype=np.complex128
            ).reshape(dim)
            sv_m = np.asarray(
                statevector(circuit.bind(bm), backend="numpy"), dtype=np.complex128
            ).reshape(dim)
            dpsi[j] = (sv_p - sv_m) * inv_2eps
        ov = dpsi @ psi.conj()
        g_fs = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
        g_fs = 0.5 * (g_fs + g_fs.T)
        f_mat = 4.0 * g_fs
        qfi_mats.append(f_mat)
        evals = np.linalg.eigvalsh(f_mat)
        ranks.append(int(np.sum(evals > rank_tol)))
        traces.append(float(np.sum(np.maximum(evals, 0.0))))

    mean_trace = float(np.mean(traces))
    mean_rank = float(np.mean(ranks))
    scale_f = float(d_params) / mean_trace
    eigs_list = [np.maximum(np.linalg.eigvalsh(scale_f * fm), 0.0) for fm in qfi_mats]
    eff_dims: list[float] = []
    norm_eff_dims: list[float] = []
    for n_val in dataset_sizes:
        kappa = (gamma * float(n_val)) / (2.0 * math.pi * math.log(float(n_val)))
        half_log_dets = np.array(
            [0.5 * float(np.sum(np.log1p(kappa * ev))) for ev in eigs_list], dtype=np.float64
        )
        max_h = float(np.max(half_log_dets))
        log_mean = max_h + math.log(float(np.mean(np.exp(half_log_dets - max_h))))
        denom = math.log(kappa) if kappa > 1.0 else math.log1p(kappa)
        d_eff = float(np.clip(2.0 * log_mean / denom, 0.0, float(d_params))) if denom > 0.0 else 0.0
        eff_dims.append(d_eff)
        norm_eff_dims.append(d_eff / float(d_params))
    return EffectiveDimensionReport(
        num_qubits=n_qubits,
        num_params=d_params,
        num_samples=num_samples,
        gamma=gamma,
        dataset_sizes=dataset_sizes,
        effective_dimensions=tuple(eff_dims),
        normalized_effective_dimensions=tuple(norm_eff_dims),
        mean_qfi_rank=mean_rank,
        mean_qfi_trace=mean_trace,
        backend="dense",
    )


def test_lazy_imports_clean_subprocess() -> None:
    """Importing and running expressibility routines must not load torch/triton/jax/flax/optax."""
    code = """
import sys
import numpy as np
import openqml
import openqml.qml
import openqml.qml.expressibility as expr

forbidden = ("torch", "triton", "jax", "flax", "optax")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported forbidden modules on import: {loaded}"

c = openqml.Circuit(3)
c = c.ry(openqml.Parameter("a"), 0).ry(openqml.Parameter("b"), 1).ry(openqml.Parameter("c"), 2)
c = c.cx(0, 1).cx(1, 2)
rep = expr.expressibility_kl(c, num_pairs=16, num_bins=20, seed=0)
assert rep.num_pairs == 16
qed = expr.quantum_effective_dimension(c, dataset_sizes=(50, 500), num_samples=4, seed=0)
assert qed.num_samples == 4

loaded_after = [m for m in forbidden if m in sys.modules]
assert not loaded_after, f"Loaded forbidden modules during execution: {loaded_after}"
"""
    env = {**os.environ, "PYTHONPATH": "src"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"Subprocess failed:\nstdout={res.stdout}\nstderr={res.stderr}"


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 6, 8, 10])
def test_meyer_wallach_single_and_batch_exact_equivalence(n_qubits: int) -> None:
    rng = np.random.default_rng(100 + n_qubits)
    batch_size = 12
    dim = 1 << n_qubits
    states = rng.normal(size=(batch_size, dim)) + 1j * rng.normal(size=(batch_size, dim))
    # Leave states unnormalized with varied scales to verify scale invariance
    scales = rng.uniform(0.2, 5.0, size=(batch_size, 1))
    states = states * scales

    batch_out = meyer_wallach_entanglement_batch(states)
    assert batch_out.shape == (batch_size,)
    assert batch_out.dtype == np.float64

    for i in range(batch_size):
        ref = _reference_meyer_wallach(states[i])
        single = meyer_wallach_entanglement(states[i])
        assert abs(single - ref) < 1e-12
        assert abs(float(batch_out[i]) - ref) < 1e-12


def test_meyer_wallach_analytic_identities_and_extreme_norms() -> None:
    # 1-qubit state -> Q = 0
    assert meyer_wallach_entanglement(np.array([1.0, 1j], dtype=np.complex128)) == 0.0

    # Product state |0000> -> Q = 0
    prod = np.zeros(16, dtype=np.complex128)
    prod[0] = 1.0
    assert abs(meyer_wallach_entanglement(prod)) < 1e-15

    # Bell and 5-qubit GHZ -> Q = 1
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    assert abs(meyer_wallach_entanglement(bell) - 1.0) < 1e-15

    ghz5 = np.zeros(32, dtype=np.complex128)
    ghz5[0] = ghz5[-1] = 1.0 / math.sqrt(2.0)
    assert abs(meyer_wallach_entanglement(ghz5) - 1.0) < 1e-15

    # 4-qubit W state -> Q = 4*(n-1)/n^2 = 12/16 = 0.75
    w4 = np.zeros(16, dtype=np.complex128)
    for k in range(4):
        w4[1 << k] = 0.5
    assert abs(meyer_wallach_entanglement(w4) - 0.75) < 1e-15

    # Extreme norm scaling should not overflow/underflow
    scaled_hi = bell * 1e120
    scaled_lo = bell * 1e-10
    assert abs(meyer_wallach_entanglement(scaled_hi) - 1.0) < 1e-12
    assert abs(meyer_wallach_entanglement(scaled_lo) - 1.0) < 1e-12
    batch_extreme = meyer_wallach_entanglement_batch(np.vstack([scaled_hi, scaled_lo]))
    np.testing.assert_allclose(batch_extreme, [1.0, 1.0], atol=1e-12)


def test_meyer_wallach_batch_validation_and_empty() -> None:
    empty = meyer_wallach_entanglement_batch(np.empty((0, 4), dtype=np.complex128))
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    with pytest.raises(ValidationError):
        meyer_wallach_entanglement_batch(np.ones(4, dtype=np.complex128))
    with pytest.raises(ValidationError):
        meyer_wallach_entanglement_batch(np.ones((2, 6), dtype=np.complex128))
    with pytest.raises(ValidationError):
        meyer_wallach_entanglement_batch(np.zeros((2, 4), dtype=np.complex128))
    with pytest.raises(ValidationError):
        bad = np.ones((2, 4), dtype=np.complex128)
        bad[1, 0] = np.nan
        meyer_wallach_entanglement_batch(bad)


def test_pairwise_fidelity_matrix_exact_equivalence() -> None:
    rng = np.random.default_rng(77)
    states = rng.normal(size=(16, 32)) + 1j * rng.normal(size=(16, 32))
    states *= rng.uniform(0.5, 3.0, size=(16, 1))

    f_mat = pairwise_fidelity_matrix(states)
    assert f_mat.shape == (16, 16)
    np.testing.assert_allclose(f_mat, f_mat.T, atol=1e-15)
    np.testing.assert_allclose(np.diag(f_mat), np.ones(16), atol=1e-13)
    assert np.all((f_mat >= 0.0) & (f_mat <= 1.0))

    unit = states / np.linalg.norm(states, axis=1, keepdims=True)
    ref = np.empty((16, 16), dtype=np.float64)
    for i in range(16):
        for j in range(16):
            ov = complex(np.vdot(unit[i], unit[j]))
            ref[i, j] = ov.real * ov.real + ov.imag * ov.imag
    np.testing.assert_allclose(f_mat, ref, atol=1e-12)

    empty_f = pairwise_fidelity_matrix(np.empty((0, 8), dtype=np.complex128))
    assert empty_f.shape == (0, 0)


def test_expressibility_kl_exact_equivalence_and_zero_param_circuit() -> None:
    c = _build_entangling_ansatz(4, layers=2)
    rep = expressibility_kl(c, num_pairs=64, num_bins=30, seed=19, backend="dense")
    ref = _reference_expressibility_kl(c, num_pairs=64, num_bins=30, seed=19)

    assert rep.num_qubits == ref.num_qubits
    assert rep.num_params == ref.num_params
    assert rep.num_pairs == ref.num_pairs
    assert abs(rep.kl_divergence - ref.kl_divergence) < 1e-12
    assert abs(rep.mean_meyer_wallach - ref.mean_meyer_wallach) < 1e-12
    assert abs(rep.std_meyer_wallach - ref.std_meyer_wallach) < 1e-12
    assert abs(rep.frame_potential - ref.frame_potential) < 1e-12
    assert abs(rep.haar_frame_potential - ref.haar_frame_potential) < 1e-15
    assert abs(rep.frame_potential_gap - ref.frame_potential_gap) < 1e-12
    assert rep.to_dict()["backend"] == "dense"

    # Zero-parameter fixed GHZ circuit: F = 1, Q = 1, std(Q) = 0
    ghz = Circuit(3).h(0).cx(0, 1).cx(1, 2)
    rep_ghz_dense = expressibility_kl(ghz, num_pairs=16, num_bins=20, seed=0, backend="dense")
    rep_ghz_mps = expressibility_kl(
        ghz, num_pairs=16, num_bins=20, seed=0, backend="mps", max_bond_dimension=8
    )
    assert abs(rep_ghz_dense.mean_meyer_wallach - 1.0) < 1e-12
    assert abs(rep_ghz_dense.std_meyer_wallach) < 1e-12
    assert abs(rep_ghz_dense.frame_potential - 1.0) < 1e-12
    assert abs(rep_ghz_dense.kl_divergence - rep_ghz_mps.kl_divergence) < 1e-12
    assert abs(rep_ghz_dense.mean_meyer_wallach - rep_ghz_mps.mean_meyer_wallach) < 1e-12


def test_expressibility_kl_chunked_matches_unchunked(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _build_entangling_ansatz(4, layers=1)
    rep_full = expressibility_kl(c, num_pairs=32, num_bins=25, seed=5)
    # Force very small batch chunks (1 pair per chunk) to verify chunk boundary logic
    monkeypatch.setattr(expr_mod, "_MAX_BATCH_BYTES", 1)
    rep_chunked = expressibility_kl(c, num_pairs=32, num_bins=25, seed=5)

    assert abs(rep_full.kl_divergence - rep_chunked.kl_divergence) < 1e-12
    assert abs(rep_full.mean_meyer_wallach - rep_chunked.mean_meyer_wallach) < 1e-12
    assert abs(rep_full.std_meyer_wallach - rep_chunked.std_meyer_wallach) < 1e-12
    assert abs(rep_full.frame_potential - rep_chunked.frame_potential) < 1e-12


def test_quantum_effective_dimension_exact_equivalence() -> None:
    c = _build_entangling_ansatz(4, layers=1)
    rep = quantum_effective_dimension(
        c, dataset_sizes=(50, 500, 5000), num_samples=8, gamma=0.8, seed=13, backend="dense"
    )
    ref = _reference_quantum_effective_dimension(
        c, dataset_sizes=(50, 500, 5000), num_samples=8, gamma=0.8, seed=13
    )

    assert rep.num_qubits == ref.num_qubits
    assert rep.num_params == ref.num_params
    assert rep.num_samples == ref.num_samples
    assert abs(rep.mean_qfi_rank - ref.mean_qfi_rank) < 1e-12
    # Independent finite differences amplify floating-point rounding by 1 / fd_eps.
    np.testing.assert_allclose(rep.mean_qfi_trace, ref.mean_qfi_trace, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rep.effective_dimensions, ref.effective_dimensions, atol=1e-12)
    np.testing.assert_allclose(
        rep.normalized_effective_dimensions, ref.normalized_effective_dimensions, atol=1e-12
    )


def test_mps_meyer_wallach_matches_dense_states() -> None:
    c = _build_entangling_ansatz(4, layers=2)
    rng = np.random.default_rng(21)
    vals = rng.uniform(0.0, 2.0 * math.pi, size=len(c.parameters))
    bind = {name: float(v) for name, v in zip(c.parameters, vals, strict=False)}
    bound = c.bind(bind)
    psi = np.asarray(statevector(bound, backend="numpy"), dtype=np.complex128).reshape(-1)
    sites = expr_mod._evolve_mps_canonical(bound, max_bond_dimension=16)

    q_dense = meyer_wallach_entanglement(psi)
    q_mps = mps_meyer_wallach_entanglement(sites)
    assert abs(q_dense - q_mps) < 1e-12


def test_haar_fidelity_bin_probs_closed_form() -> None:
    for n_qubits in (1, 2, 4, 8, 64, 1024):
        probs = haar_fidelity_bin_probs(n_qubits, num_bins=50)
        assert probs.shape == (50,)
        assert np.all(np.isfinite(probs))
        assert np.all(probs >= 0.0)
        assert abs(float(np.sum(probs)) - 1.0) < 1e-12

    # For n=1 (d=2), P_Haar(F) = 1 is uniform on [0, 1]
    p1 = haar_fidelity_bin_probs(1, num_bins=10)
    np.testing.assert_allclose(p1, np.full(10, 0.1), atol=1e-14)


def test_perf_expressibility_and_meyer_wallach_speedup() -> None:
    """Verify batched expressibility and Meyer-Wallach significantly outperform scalar loops."""
    c6 = _build_entangling_ansatz(6, layers=2)

    t0 = time.perf_counter()
    rep_opt = expressibility_kl(c6, num_pairs=64, num_bins=50, seed=42)
    t_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    rep_ref = _reference_expressibility_kl(c6, num_pairs=64, num_bins=50, seed=42)
    t_ref = time.perf_counter() - t0

    assert abs(rep_opt.kl_divergence - rep_ref.kl_divergence) < 1e-12
    assert abs(rep_opt.mean_meyer_wallach - rep_ref.mean_meyer_wallach) < 1e-12
    assert abs(rep_opt.frame_potential - rep_ref.frame_potential) < 1e-12
    assert t_ref / max(t_opt, 1e-9) > 5.0

    rng = np.random.default_rng(99)
    states = rng.normal(size=(128, 1 << 8)) + 1j * rng.normal(size=(128, 1 << 8))
    states /= np.linalg.norm(states, axis=1, keepdims=True)

    t0 = time.perf_counter()
    mw_opt = meyer_wallach_entanglement_batch(states)
    t_mw_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    mw_ref = np.array([_reference_meyer_wallach(states[i]) for i in range(128)])
    t_mw_ref = time.perf_counter() - t0

    np.testing.assert_allclose(mw_opt, mw_ref, atol=1e-12)
    assert t_mw_ref / max(t_mw_opt, 1e-9) > 3.0
