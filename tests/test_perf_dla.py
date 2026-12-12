"""Correctness and performance tests for Dynamical Lie Algebra (DLA) and g-sim."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.ir.core import Circuit
from openqml.ir.dla import (
    DLAReport,
    GSimPlan,
    _key_to_label,
    _pauli_commutes,
    _pauli_key,
    _pauli_matrix,
    _pauli_mul,
    _popcount_u64,
    _real_commutator,
    _sparse_dot,
    _symp_parity_u64,
    compute_dla,
    extract_circuit_generators,
)
from openqml.ir.observables import Hamiltonian, PauliString


def _tfim_pauli_gens(n: int) -> list[str]:
    gens: list[str] = []
    for i in range(n):
        chars = ["I"] * n
        chars[i] = "X"
        gens.append("".join(chars))
    for i in range(n - 1):
        chars = ["I"] * n
        chars[i] = "Z"
        chars[i + 1] = "Z"
        gens.append("".join(chars))
    return gens


def _summed_tfim_gens(n: int) -> list[Hamiltonian]:
    hx = Hamiltonian(tuple(PauliString("I" * i + "X" + "I" * (n - 1 - i), 1.0) for i in range(n)))
    hzz = Hamiltonian(
        tuple(PauliString("I" * i + "ZZ" + "I" * (n - 2 - i), 1.0) for i in range(n - 1))
    )
    return [hx, hzz]


def _su_pauli_gens(n: int) -> list[str]:
    gens: list[str] = []
    for i in range(n):
        for axis in ("X", "Y"):
            chars = ["I"] * n
            chars[i] = axis
            gens.append("".join(chars))
    for i in range(n - 1):
        chars = ["I"] * n
        chars[i] = "Z"
        chars[i + 1] = "Z"
        gens.append("".join(chars))
    return gens


def _hea_cx_circuit(n: int) -> Circuit:
    c = Circuit(n)
    for i in range(n):
        c = c.rx(0.2, i).ry(0.3, i)
    for i in range(n - 1):
        c = c.cx(i, i + 1)
    return c


def _dense_hamiltonian(ham: PauliString | Hamiltonian | str, num_qubits: int) -> np.ndarray:
    d = 1 << num_qubits
    mat = np.zeros((d, d), dtype=np.complex128)
    if isinstance(ham, str):
        return _pauli_matrix(_pauli_key(ham), num_qubits)
    if isinstance(ham, PauliString):
        return float(np.real(ham.coefficient)) * _pauli_matrix(_pauli_key(ham.paulis), num_qubits)
    for term in ham.terms:
        mat += float(np.real(term.coefficient)) * _pauli_matrix(_pauli_key(term.paulis), num_qubits)
    return mat


def _expm_hermitian(h_mat: np.ndarray, angle: float) -> np.ndarray:
    evals, evecs = np.linalg.eigh(h_mat)
    return (evecs * np.exp(-1.0j * angle * evals)) @ evecs.conj().T


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    """Importing openqml, openqml.ir, and openqml.ir.dla must not import heavy ML backends."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.ir\n"
        "import openqml.ir.dla\n"
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'\n"
    )
    env = dict(os.environ)
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src_path + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_symplectic_bitpacked_pauli_algebra_exactness() -> None:
    """Bit-packed symplectic helpers match dense matrix commutators and handle n > 64."""
    labels = ["IXYZ", "ZYXI", "YYZZ", "XIZI", "IIII", "YYYY"]
    for a in labels:
        ka = _pauli_key(a)
        assert _key_to_label(ka, 4) == a
        ma = _pauli_matrix(ka, 4)
        for b in labels:
            kb = _pauli_key(b)
            mb = _pauli_matrix(kb, 4)
            phase, kc = _pauli_mul(ka, kb, 4)
            mc = _pauli_matrix(kc, 4)
            assert np.allclose(ma @ mb, phase * mc, atol=1e-12)
            comm_mat = ma @ mb - mb @ ma
            expected_commutes = bool(np.allclose(comm_mat, 0.0, atol=1e-12))
            assert _pauli_commutes(ka, kb) == expected_commutes

            sparse_comm = _real_commutator({ka: 1.0}, {kb: 1.0}, 4, tol=1e-12)
            if expected_commutes:
                assert sparse_comm == {}
            else:
                reconstructed = sum(
                    v * _pauli_matrix(k, 4) for k, v in sparse_comm.items()
                )
                assert np.allclose(-1.0j * comm_mat, reconstructed, atol=1e-12)

    # Vectorized uint64 parity and popcount checks
    rng = np.random.default_rng(7)
    vals = rng.integers(0, np.uint64(1 << 40), size=256, dtype=np.uint64)
    pop = _popcount_u64(vals)
    par = _symp_parity_u64(vals, 40)
    for v, p, pr in zip(vals.tolist(), pop.tolist(), par.tolist(), strict=True):
        assert p == v.bit_count()
        assert pr == bool(v.bit_count() & 1)

    # Round-trip and commutator beyond 64 qubits (n = 72)
    long_a = "X" + "I" * 70 + "Z"
    long_b = "Y" + "I" * 70 + "Z"
    ka_l = _pauli_key(long_a)
    kb_l = _pauli_key(long_b)
    assert _key_to_label(ka_l, 72) == long_a
    assert not _pauli_commutes(ka_l, kb_l)
    comm_l = _real_commutator({ka_l: 1.0}, {kb_l: 1.0}, 72, tol=1e-12)
    assert len(comm_l) == 1
    k_res, v_res = next(iter(comm_l.items()))
    assert _key_to_label(k_res, 72) == "Z" + "I" * 71
    assert math.isclose(v_res, 2.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("n", "expected_dim"),
    [
        (4, 28),
        (6, 66),
        (8, 120),
        (10, 190),
    ],
)
def test_compute_dla_tfim_monomial_dimensions_and_orthonormality(n: int, expected_dim: int) -> None:
    report = compute_dla(_tfim_pauli_gens(n))
    assert report.num_qubits == n
    assert report.dim == expected_dim
    assert report.is_polynomial_regime
    assert not report.is_full_su
    assert len(report.basis) == expected_dim
    assert len(report._sparse_basis) == expected_dim

    # Basis vectors are pairwise orthonormal in Pauli inner product
    for i, bi in enumerate(report._sparse_basis):
        assert math.isclose(_sparse_dot(bi, bi), 1.0, abs_tol=1e-12)
        if i < 12:
            for j in range(i + 1, min(expected_dim, 12)):
                assert math.isclose(_sparse_dot(bi, report._sparse_basis[j]), 0.0, abs_tol=1e-12)


def test_compute_dla_full_su_and_general_circuit_closures() -> None:
    rep_su3 = compute_dla(_su_pauli_gens(3))
    assert rep_su3.dim == 63
    assert rep_su3.is_full_su

    rep_su4 = compute_dla(_su_pauli_gens(4))
    assert rep_su4.dim == 255
    assert rep_su4.is_full_su

    # Multi-term HEA CX circuit also generates full su(2^n)
    rep_cx3 = compute_dla(_hea_cx_circuit(3))
    assert rep_cx3.dim == 63
    assert rep_cx3.is_full_su

    rep_cx4 = compute_dla(_hea_cx_circuit(4))
    assert rep_cx4.dim == 255
    assert rep_cx4.is_full_su

    # Summed translation-invariant TFIM has O(n^2) DLA
    for n, expected in ((4, 16), (6, 36), (8, 64)):
        rep = compute_dla(_summed_tfim_gens(n))
        assert rep.dim == expected
        assert rep.is_polynomial_regime
        # Verify full Gram matrix is identity
        gram = np.array(
            [[_sparse_dot(bi, bj) for bj in rep._sparse_basis] for bi in rep._sparse_basis],
            dtype=np.float64,
        )
        assert np.allclose(gram, np.eye(expected), atol=1e-10)


def test_compute_dla_high_qubit_count_and_limits() -> None:
    # > 64 qubits (n = 70) monomial and multi-term generators
    g_x0 = "X" + "I" * 69
    g_z0z1 = "ZZ" + "I" * 68
    g_x1 = "IX" + "I" * 68
    rep_mono = compute_dla([g_x0, g_x1, g_z0z1])
    assert rep_mono.dim == 6

    h_sum = Hamiltonian((PauliString(g_x0, 1.0), PauliString(g_x1, 1.0)))
    rep_multi = compute_dla([h_sum, PauliString(g_z0z1, 1.0)])
    assert rep_multi.dim == 4

    # Empty & identity-only
    assert compute_dla([], num_qubits=3).dim == 0
    assert compute_dla(["III"], num_qubits=3).dim == 0

    # max_dim enforcement
    with pytest.raises(ResourceError):
        compute_dla(_tfim_pauli_gens(6), max_dim=20)
    with pytest.raises(ResourceError):
        compute_dla(_hea_cx_circuit(3), max_dim=15)


def test_killing_form_rank_matches_exact_structure_constants() -> None:
    # Abelian algebra -> Killing rank 0
    rep_ab = compute_dla(["ZI", "IZ"], compute_killing_rank=True)
    assert rep_ab.dim == 2
    assert rep_ab.killing_form_rank == 0

    # Reductive u(1) + su(2) -> dim 4, Killing rank 3
    rep_red = compute_dla(["XI", "ZI", "IZ"], compute_killing_rank=True)
    assert rep_red.dim == 4
    assert rep_red.killing_form_rank == 3

    # Semisimple TFIM n=4 (so(8), dim 28) -> full Killing rank 28
    rep_tfim4 = compute_dla(_tfim_pauli_gens(4), compute_killing_rank=True)
    assert rep_tfim4.dim == 28
    assert rep_tfim4.killing_form_rank == 28

    # Multi-term summed TFIM n=4 -> compare against direct Tr(ad_a @ ad_b)
    rep_sum4 = compute_dla(_summed_tfim_gens(4), compute_killing_rank=True)
    ads = [rep_sum4.adjoint_matrix(b) for b in rep_sum4.basis]
    k_ref = np.array(
        [[float(np.trace(ads[i] @ ads[j])) for j in range(rep_sum4.dim)] for i in range(rep_sum4.dim)],
        dtype=np.float64,
    )
    svals = np.linalg.svd(k_ref, compute_uv=False)
    ref_rank = int(np.sum(svals > 1e-10 * max(1.0, float(svals[0]))))
    assert rep_sum4.killing_form_rank == ref_rank


def test_barren_plateau_state_g_purity_and_variance_bound_match_dense_reference() -> None:
    rng = np.random.default_rng(123)

    for label, report in (
        ("tfim_monomial_n4", compute_dla(_tfim_pauli_gens(4))),
        ("summed_tfim_n4", compute_dla(_summed_tfim_gens(4))),
        ("hea_cx_n3", compute_dla(_hea_cx_circuit(3))),
    ):
        n = report.num_qubits
        d = 1 << n
        psi = rng.normal(size=d) + 1j * rng.normal(size=d)
        psi /= np.linalg.norm(psi)
        rho_pure = np.outer(psi, psi.conj())

        # Random mixed state
        a_mat = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho_mixed = a_mat @ a_mat.conj().T
        rho_mixed /= np.trace(rho_mixed)

        # Brute-force dense reference: P_g(rho) = (1/d) sum_m Tr(B_m rho)^2
        dense_basis = [_dense_hamiltonian(b, n) for b in report.basis]
        ref_zero = sum(float(np.real(b[0, 0])) ** 2 for b in dense_basis) / d
        ref_pure = sum(float(np.real(np.einsum("ij,ji->", b, rho_pure))) ** 2 for b in dense_basis) / d
        ref_mixed = (
            sum(float(np.real(np.einsum("ij,ji->", b, rho_mixed))) ** 2 for b in dense_basis) / d
        )

        assert math.isclose(report.state_g_purity(None), ref_zero, rel_tol=1e-11, abs_tol=1e-12), label
        assert math.isclose(report.state_g_purity(psi), ref_pure, rel_tol=1e-11, abs_tol=1e-12), label
        assert math.isclose(report.state_g_purity(rho_pure), ref_pure, rel_tol=1e-11, abs_tol=1e-12), label
        assert math.isclose(report.state_g_purity(rho_mixed), ref_mixed, rel_tol=1e-11, abs_tol=1e-12), label

        obs = "ZZ" + "I" * (n - 2)
        obs_mat = _dense_hamiltonian(obs, n)
        ref_obs_purity = (
            sum(float(np.real(np.einsum("ij,ji->", b, obs_mat))) ** 2 for b in dense_basis) / d
        )
        assert math.isclose(report.g_purity(obs), ref_obs_purity, rel_tol=1e-11, abs_tol=1e-12), label
        assert math.isclose(
            report.variance_bound(obs, state=psi),
            ref_pure * ref_obs_purity / report.dim,
            rel_tol=1e-11,
            abs_tol=1e-12,
        ), label


def test_gsim_exact_equivalence_against_dense_statevector_evolution() -> None:
    """Verify Givens, Rodrigues, and cached-eigh g-sim paths match exact dense evolution."""
    rng = np.random.default_rng(2026)

    # 1. Monomial TFIM (Givens fast path)
    gens_mono = _tfim_pauli_gens(4)
    plan_mono = GSimPlan(gens_mono)
    angles_mono = rng.uniform(-1.2, 1.2, size=len(gens_mono))
    obs_mono = Hamiltonian((PauliString("IIII", 0.35), PauliString("ZZII", 0.8), PauliString("IXII", -0.5)))

    psi = np.zeros(16, dtype=np.complex128)
    psi[0] = 1.0
    for theta, gen in zip(angles_mono, gens_mono, strict=True):
        psi = _expm_hermitian(_dense_hamiltonian(gen, 4), float(theta)) @ psi
    expected_mono = float(np.real(psi.conj() @ (_dense_hamiltonian(obs_mono, 4) @ psi)))
    actual_mono = plan_mono.expectation(angles_mono, obs_mono)
    assert math.isclose(actual_mono, expected_mono, rel_tol=1e-11, abs_tol=1e-11)

    # 2. Mixed single-Pauli + multi-term generators (Rodrigues + cached-eigh paths)
    h_mix = Hamiltonian((PauliString("ZZII", 0.7), PauliString("IZZI", 0.4), PauliString("IIZZ", 0.5)))
    gens_mix: list[PauliString | Hamiltonian | str] = ["XIII", "IXII", "IIXI", "IIIX", h_mix]
    plan_mix = GSimPlan(gens_mix)
    angles_mix = rng.uniform(-1.0, 1.0, size=10)
    gidx_mix = [0, 1, 2, 3, 4, 4, 1, 2, 4, 0]
    obs_mix = h_mix + PauliString("XIII", 0.25)

    psi2 = np.zeros(16, dtype=np.complex128)
    psi2[0] = 1.0
    for theta, gidx in zip(angles_mix, gidx_mix, strict=True):
        psi2 = _expm_hermitian(_dense_hamiltonian(gens_mix[gidx], 4), float(theta)) @ psi2
    expected_mix = float(np.real(psi2.conj() @ (_dense_hamiltonian(obs_mix, 4) @ psi2)))
    actual_mix = plan_mix.expectation(angles_mix, obs_mix) if len(gidx_mix) == len(gens_mix) else plan_mix.expectation(angles_mix, obs_mix, gate_indices=gidx_mix)
    assert math.isclose(actual_mix, expected_mix, rel_tol=1e-11, abs_tol=1e-11)

    # 3. Pure multi-term summed TFIM (cached-eigh path, repeated calls)
    gens_sum = _summed_tfim_gens(4)
    plan_sum = GSimPlan(gens_sum)
    angles_sum = rng.uniform(-0.9, 0.9, size=8)
    gidx_sum = [0, 1, 0, 1, 0, 1, 0, 1]
    obs_sum = gens_sum[1]

    psi3 = np.zeros(16, dtype=np.complex128)
    psi3[0] = 1.0
    for theta, gidx in zip(angles_sum, gidx_sum, strict=True):
        psi3 = _expm_hermitian(_dense_hamiltonian(gens_sum[gidx], 4), float(theta)) @ psi3
    expected_sum = float(np.real(psi3.conj() @ (_dense_hamiltonian(obs_sum, 4) @ psi3)))
    assert math.isclose(
        plan_sum.expectation(angles_sum, obs_sum, gate_indices=gidx_sum),
        expected_sum,
        rel_tol=1e-11,
        abs_tol=1e-11,
    )
    # Second call exercises cached eigendecomposition
    assert math.isclose(
        plan_sum.expectation(angles_sum, obs_sum, gate_indices=gidx_sum),
        expected_sum,
        rel_tol=1e-11,
        abs_tol=1e-11,
    )

    # Observable outside DLA span raises ValidationError
    with pytest.raises(ValidationError):
        plan_mono.expectation(angles_mono, "ZIII")


def test_dla_and_gsim_performance_budgets() -> None:
    """Verify multi-qubit DLA closure, barren plateau, and g-sim complete well within budgets."""
    t0 = time.perf_counter()
    rep_su5 = compute_dla(_su_pauli_gens(5))
    t_su5 = time.perf_counter() - t0
    assert rep_su5.dim == 1023
    assert t_su5 < 1.0

    t0 = time.perf_counter()
    rep_tfim12 = compute_dla(_tfim_pauli_gens(12))
    t_tfim12 = time.perf_counter() - t0
    assert rep_tfim12.dim == 276
    assert t_tfim12 < 0.5

    t0 = time.perf_counter()
    rep_cx4 = compute_dla(_hea_cx_circuit(4))
    t_cx4 = time.perf_counter() - t0
    assert rep_cx4.dim == 255
    assert t_cx4 < 0.5

    rng = np.random.default_rng(99)
    rep_tfim8 = compute_dla(_tfim_pauli_gens(8))
    psi8 = rng.normal(size=256) + 1j * rng.normal(size=256)
    psi8 /= np.linalg.norm(psi8)
    t0 = time.perf_counter()
    p_val = rep_tfim8.state_g_purity(psi8)
    t_purity = time.perf_counter() - t0
    assert 0.0 <= p_val <= 1.0
    assert t_purity < 0.2

    plan8 = GSimPlan(_tfim_pauli_gens(8))
    angles8 = rng.uniform(-1.0, 1.0, size=len(plan8.generators))
    t0 = time.perf_counter()
    for _ in range(10):
        _ = plan8.expectation(angles8, "ZZ" + "I" * 6)
    t_gsim = time.perf_counter() - t0
    assert t_gsim < 0.2
