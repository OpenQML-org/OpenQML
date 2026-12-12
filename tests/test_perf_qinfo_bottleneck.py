"""Correctness, numerical precision, and performance tests for qinfo_bottleneck."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.sim.qinfo_bottleneck import (
    QuantumInformationBottleneck,
    _validate_density_matrix,
    analyze_entanglement_spectrum,
    compress_state_adaptive,
)


def _random_pure_state(rng: np.random.Generator, n_qubits: int) -> np.ndarray:
    dim = 1 << n_qubits
    vec = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    return vec / np.linalg.norm(vec)


def _random_density_matrix(
    rng: np.random.Generator, dim: int, rank: int | None = None
) -> np.ndarray:
    r = dim if rank is None else rank
    mat = rng.standard_normal((dim, r)) + 1j * rng.standard_normal((dim, r))
    rho = mat @ mat.conj().T
    return rho / np.trace(rho)


def _naive_partial_trace(rho: np.ndarray, n_qubits: int, keep_qubits: tuple[int, ...]) -> np.ndarray:
    keep = list(keep_qubits)
    traced = [q for q in range(n_qubits) if q not in keep]
    dim_a = 1 << len(keep)
    dim_b = 1 << len(traced)
    order = keep + traced
    tensor = rho.reshape((2,) * (2 * n_qubits))
    axes = order + [q + n_qubits for q in order]
    permuted = np.transpose(tensor, axes=axes).reshape((dim_a, dim_b, dim_a, dim_b))
    out = np.zeros((dim_a, dim_a), dtype=np.complex128)
    for b in range(dim_b):
        out += permuted[:, b, :, b]
    return out


def _naive_uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    er, ur = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    es, us = np.linalg.eigh(0.5 * (sigma + sigma.conj().T))
    sr = (ur * np.sqrt(np.clip(er, 0.0, None))[None, :]) @ ur.conj().T
    ss = (us * np.sqrt(np.clip(es, 0.0, None))[None, :]) @ us.conj().T
    svals = np.linalg.svd(sr @ ss, compute_uv=False)
    return float(np.clip(np.sum(svals) ** 2, 0.0, 1.0))


def _naive_vn_entropy(rho: np.ndarray, log_base: float = 2.0) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = np.clip(evals, 0.0, 1.0)
    evals = evals / np.sum(evals)
    active = evals[evals > 1e-15]
    return float(max(0.0, -np.sum(active * np.log(active)) / np.log(log_base)))


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.sim\n"
        "import openqml.sim.qinfo_bottleneck\n"
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}\n"
        "loaded = sorted(forbidden.intersection(sys.modules))\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "n_qubits,cut,subsystem_a",
    [
        (4, None, None),
        (6, 2, None),
        (6, None, (3, 4, 5)),
        (6, None, (0, 2, 5)),
        (8, 3, None),
    ],
)
def test_entanglement_spectrum_exact_equivalence(
    n_qubits: int,
    cut: int | None,
    subsystem_a: tuple[int, ...] | None,
) -> None:
    rng = np.random.default_rng(100 + n_qubits)
    psi = _random_pure_state(rng, n_qubits)

    rep = analyze_entanglement_spectrum(psi, cut=cut, subsystem_a=subsystem_a, log_base=2.0)
    rho_full = np.outer(psi, psi.conj())
    rho_a = _naive_partial_trace(rho_full, n_qubits, rep.subsystem_a)

    expected_vn = _naive_vn_entropy(rho_a, log_base=2.0)
    expected_purity = float(np.real(np.trace(rho_a @ rho_a)))
    expected_renyi2 = float(-np.log2(expected_purity))

    assert np.isclose(rep.von_neumann_entropy, expected_vn, atol=1e-10)
    assert np.isclose(rep.purity, expected_purity, atol=1e-10)
    assert np.isclose(rep.renyi2_entropy, expected_renyi2, atol=1e-10)
    assert np.isclose(np.sum(rep.schmidt_probabilities), 1.0, atol=1e-12)
    assert np.all(np.diff(rep.schmidt_values) <= 1e-14)


def test_entanglement_spectrum_bell_and_ghz_circuits() -> None:
    bell = Circuit(2).h(0).cx(0, 1)
    rep_bell = analyze_entanglement_spectrum(bell)
    assert rep_bell.schmidt_rank == 2
    assert np.isclose(rep_bell.von_neumann_entropy, 1.0, atol=1e-12)
    assert np.isclose(rep_bell.renyi2_entropy, 1.0, atol=1e-12)
    assert np.isclose(rep_bell.purity, 0.5, atol=1e-12)

    ghz = Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3)
    rep_ghz = analyze_entanglement_spectrum(ghz, log_base=np.e)
    assert rep_ghz.schmidt_rank == 2
    assert np.isclose(rep_ghz.von_neumann_entropy, np.log(2.0), atol=1e-12)


@pytest.mark.parametrize("subsystem_a", [None, (3, 4, 5), (0, 2, 4)])
def test_compress_state_adaptive_exact_reconstruction(
    subsystem_a: tuple[int, ...] | None,
) -> None:
    rng = np.random.default_rng(2025)
    psi = _random_pure_state(rng, 6)
    report = compress_state_adaptive(psi, target_fidelity=0.9, subsystem_a=subsystem_a)

    assert report.met_target
    assert np.isclose(np.linalg.norm(report.compressed_state), 1.0, atol=1e-12)

    expected_fid = float(np.sum(report.original_spectrum.schmidt_probabilities[: report.kept_rank]))
    assert np.isclose(report.achieved_fidelity, expected_fid, atol=1e-10)
    assert np.isclose(report.discarded_weight, 1.0 - expected_fid, atol=1e-10)

    overlap = np.vdot(psi, report.compressed_state)
    direct_fid = float(np.real(overlap * np.conj(overlap)))
    assert np.isclose(direct_fid, report.achieved_fidelity, atol=1e-12)


@pytest.mark.parametrize(
    "keep_qubits",
    [
        (0, 1, 2),
        (3, 4, 5),
        (0, 2, 4),
        (1, 5),
        (4, 1, 0),
    ],
)
def test_partial_trace_exact_equivalence(keep_qubits: tuple[int, ...]) -> None:
    rng = np.random.default_rng(77)
    n_qubits = 6
    rho = _random_density_matrix(rng, 1 << n_qubits)

    actual = QuantumInformationBottleneck.partial_trace(rho, keep_qubits=keep_qubits)
    expected = _naive_partial_trace(rho, n_qubits, keep_qubits)

    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, atol=1e-12)
    assert np.isclose(np.real(np.trace(actual)), 1.0, atol=1e-12)


def test_entropy_and_fidelity_exact_equivalence() -> None:
    rng = np.random.default_rng(314)
    rho_full = _random_density_matrix(rng, 32)
    sig_full = _random_density_matrix(rng, 32)
    rho_low = _random_density_matrix(rng, 32, rank=5)
    sig_low = _random_density_matrix(rng, 32, rank=7)

    for rho in (rho_full, rho_low):
        vn = QuantumInformationBottleneck.von_neumann_entropy(rho, log_base=2.0)
        assert np.isclose(vn, _naive_vn_entropy(rho, 2.0), atol=1e-12)

        vn_nats = QuantumInformationBottleneck.von_neumann_entropy(rho, log_base=np.e)
        assert np.isclose(vn_nats, _naive_vn_entropy(rho, np.e), atol=1e-12)

        r2 = QuantumInformationBottleneck.renyi2_entropy(rho, log_base=2.0)
        expected_r2 = float(-np.log2(np.real(np.trace(rho @ rho))))
        assert np.isclose(r2, expected_r2, atol=1e-12)

    for a, b in ((rho_full, sig_full), (rho_low, sig_low), (rho_full, sig_low), (rho_low, rho_low)):
        f_ab = QuantumInformationBottleneck.state_fidelity(a, b)
        f_ba = QuantumInformationBottleneck.state_fidelity(b, a)
        f_ref = _naive_uhlmann_fidelity(a, b)
        assert np.isclose(f_ab, f_ref, atol=1e-10)
        assert np.isclose(f_ab, f_ba, atol=1e-10)

    psi = _random_pure_state(rng, 5)
    f_pm = QuantumInformationBottleneck.state_fidelity(psi, rho_full)
    f_mp = QuantumInformationBottleneck.state_fidelity(rho_full, psi)
    assert np.isclose(f_pm, float(np.real(np.vdot(psi, rho_full @ psi))), atol=1e-12)
    assert np.isclose(f_pm, f_mp, atol=1e-12)


def test_holevo_and_data_processing_inequality() -> None:
    rng = np.random.default_rng(999)
    qib = QuantumInformationBottleneck(log_base=2.0)

    # Pure ensemble with non-uniform and zero priors
    pure_states = [_random_pure_state(rng, 6) for _ in range(5)]
    priors = [0.35, 0.25, 0.20, 0.20, 0.0]

    chi_pure = qib.holevo_information(pure_states, priors)
    rho_avg = sum(p * np.outer(v, v.conj()) for p, v in zip(priors, pure_states))
    assert np.isclose(chi_pure, _naive_vn_entropy(rho_avg, 2.0), atol=1e-11)

    chi_red_prefix = qib.reduced_holevo_information(pure_states, priors, cut=3)
    chi_red_suffix = qib.reduced_holevo_information(pure_states, priors, subsystem_a=(3, 4, 5))
    chi_red_noncontig = qib.reduced_holevo_information(pure_states, priors, subsystem_a=(0, 2, 5))

    for sub_a, chi_red in [
        ((0, 1, 2), chi_red_prefix),
        ((3, 4, 5), chi_red_suffix),
        ((0, 2, 5), chi_red_noncontig),
    ]:
        red_rhos = [
            _naive_partial_trace(np.outer(v, v.conj()), 6, sub_a) for v in pure_states
        ]
        red_avg = sum(p * r for p, r in zip(priors, red_rhos))
        ref_chi = _naive_vn_entropy(red_avg, 2.0) - sum(
            p * _naive_vn_entropy(r, 2.0) for p, r in zip(priors, red_rhos) if p > 0
        )
        assert np.isclose(chi_red, ref_chi, atol=1e-11)
        assert chi_red <= chi_pure + 1e-11

    # Mixed + pure hybrid ensemble
    mixed_states = [_random_density_matrix(rng, 16) for _ in range(3)] + [
        _random_pure_state(rng, 4)
    ]
    h_priors = [0.3, 0.2, 0.25, 0.25]
    chi_hybrid = qib.holevo_information(mixed_states, h_priors)
    rhos_full = [s if s.ndim == 2 else np.outer(s, s.conj()) for s in mixed_states]
    avg_h = sum(p * r for p, r in zip(h_priors, rhos_full))
    ref_hybrid = _naive_vn_entropy(avg_h, 2.0) - sum(
        p * _naive_vn_entropy(r, 2.0) for p, r in zip(h_priors, rhos_full)
    )
    assert np.isclose(chi_hybrid, ref_hybrid, atol=1e-11)


def test_rate_distortion_frontier_pure_and_mixed_equivalence() -> None:
    rng = np.random.default_rng(1234)
    qib = QuantumInformationBottleneck(subsystem_a=(0, 2, 4), log_base=2.0)

    # Pure ensemble
    pure_states = [_random_pure_state(rng, 6) for _ in range(4)]
    priors = [0.4, 0.3, 0.2, 0.1]
    frontier = qib.rate_distortion_frontier(
        pure_states, priors, ranks=[1, 2, 4, 8], beta=2.0, pareto_only=False
    )
    assert len(frontier) == 4
    base_chi = qib.holevo_information(pure_states, priors)

    for pt in frontier:
        comp_vecs = []
        ref_fid = 0.0
        ref_ent = 0.0
        for p, v in zip(priors, pure_states):
            rep = compress_state_adaptive(
                v,
                target_fidelity=1.0,
                subsystem_a=(0, 2, 4),
                min_rank=pt.rank,
                max_rank=pt.rank,
            )
            comp_vecs.append(rep.compressed_state)
            ref_fid += p * rep.achieved_fidelity
            ref_ent += p * rep.compressed_spectrum.von_neumann_entropy
        ref_chi = qib.holevo_information(comp_vecs, priors)
        assert np.isclose(pt.mean_fidelity, ref_fid, atol=1e-10)
        assert np.isclose(pt.distortion, max(0.0, 1.0 - ref_fid), atol=1e-10)
        assert np.isclose(pt.holevo_chi, ref_chi, atol=1e-10)
        assert np.isclose(pt.holevo_retention, ref_chi / base_chi, atol=1e-10)
        assert np.isclose(pt.mean_entanglement_entropy, ref_ent, atol=1e-10)

    # Mixed + pure hybrid ensemble
    mixed_states = [_random_density_matrix(rng, 16) for _ in range(3)] + [
        _random_pure_state(rng, 4)
    ]
    m_priors = [0.4, 0.2, 0.3, 0.1]
    m_frontier = qib.rate_distortion_frontier(
        mixed_states, m_priors, ranks=[1, 2, 4, 8, 16], beta=1.5, pareto_only=False
    )
    assert len(m_frontier) == 5
    # At full rank k=16, distortion must be 0 and Holevo retention must be 1
    full_pt = m_frontier[-1]
    assert full_pt.rank == 16
    assert np.isclose(full_pt.distortion, 0.0, atol=1e-10)
    assert np.isclose(full_pt.mean_fidelity, 1.0, atol=1e-10)
    assert np.isclose(full_pt.holevo_retention, 1.0, atol=1e-10)

    selected = qib.select_operating_point(m_frontier, min_fidelity=0.8, beta=1.5, objective="rd")
    assert selected.mean_fidelity >= 0.8 - 1e-12


def test_density_matrix_validation_preserves_strict_checks() -> None:
    rng = np.random.default_rng(55)
    valid = _random_density_matrix(rng, 8, rank=2)
    out = _validate_density_matrix(valid)
    assert np.allclose(out, valid, atol=1e-12)

    # Non-Hermitian beyond 1e-8 tolerance
    bad_herm = valid.copy()
    bad_herm[0, 1] += 5e-8
    with pytest.raises(ValidationError, match="Hermitian"):
        _validate_density_matrix(bad_herm)

    # Non-PSD beyond -1e-8 tolerance (both subtle and large)
    diag_subtle = np.diag([1.0 + 5e-8, -5e-8, 0.0, 0.0]).astype(np.complex128)
    with pytest.raises(ValidationError, match="positive semidefinite"):
        _validate_density_matrix(diag_subtle)

    diag_large = np.diag([1.2, -0.2, 0.0, 0.0]).astype(np.complex128)
    with pytest.raises(ValidationError, match="positive semidefinite"):
        _validate_density_matrix(diag_large)

    # Near-zero negative eigenvalue within -1e-8 tolerance still passes
    diag_ok = np.diag([1.0 + 5e-9, -5e-9, 0.0, 0.0]).astype(np.complex128)
    ok_out = _validate_density_matrix(diag_ok)
    assert np.isclose(np.real(np.trace(ok_out)), 1.0, atol=1e-12)


def test_performance_benchmarks_multi_qubit_workloads() -> None:
    rng = np.random.default_rng(42)
    qib = QuantumInformationBottleneck()

    # 12-qubit pure entanglement spectrum
    psi12 = _random_pure_state(rng, 12)
    t0 = time.perf_counter()
    rep12 = analyze_entanglement_spectrum(psi12)
    t_ent = time.perf_counter() - t0
    assert rep12.von_neumann_entropy > 0.0
    assert t_ent < 0.5

    # 8-qubit mixed partial trace
    rho8 = _random_density_matrix(rng, 256)
    t0 = time.perf_counter()
    red = QuantumInformationBottleneck.partial_trace(rho8, keep_qubits=(0, 1, 2, 3))
    t_pt = time.perf_counter() - t0
    assert red.shape == (16, 16)
    assert t_pt < 0.5

    # 8-qubit pure-ensemble Holevo & Rate-Distortion frontier
    pure_ens = [_random_pure_state(rng, 8) for _ in range(6)]
    t0 = time.perf_counter()
    chi = qib.holevo_information(pure_ens)
    t_hol = time.perf_counter() - t0
    assert chi > 0.0
    assert t_hol < 0.2

    t0 = time.perf_counter()
    frontier = qib.rate_distortion_frontier(pure_ens)
    t_rd = time.perf_counter() - t0
    assert len(frontier) >= 1
    assert t_rd < 0.5
