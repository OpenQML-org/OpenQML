"""Correctness and performance tests for bit-packed sparse Pauli algebra,
observable grouping, matrix-free statevector action, and Heisenberg propagation.
"""

from __future__ import annotations

import itertools
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.sim.sparse_pauli import (
    SparsePauliPlan,
    SparsePauliSum,
    apply_pauli_sum_to_statevector,
    fast_hadamard_transform,
    group_pauli_terms,
    pauli_commutation_matrix,
    pauli_expectation_value,
    pauli_product_masks,
    pauli_qwc_matrix,
    walsh_pauli_z_decompose,
)

_PAULI_MATS = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def _dense_pauli_matrix(pauli: str) -> np.ndarray:
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in pauli:
        mat = np.kron(mat, _PAULI_MATS[ch])
    return mat


def _dense_sum_matrix(paulis: list[str], coeffs: np.ndarray) -> np.ndarray:
    dim = 1 << len(paulis[0])
    out = np.zeros((dim, dim), dtype=np.complex128)
    for p, c in zip(paulis, coeffs):
        out += c * _dense_pauli_matrix(p)
    return out


def _random_pauli_strings(
    rng: np.random.Generator, num_qubits: int, num_terms: int, *, p_id: float = 0.65
) -> tuple[list[str], np.ndarray]:
    probs = [p_id, (1.0 - p_id) / 3.0, (1.0 - p_id) / 3.0, (1.0 - p_id) / 3.0]
    alphabet = np.array(["I", "X", "Y", "Z"])
    chars = rng.choice(alphabet, size=(num_terms, num_qubits), p=probs)
    strings = ["".join(row) for row in chars]
    coeffs = rng.normal(size=num_terms)
    return strings, coeffs


def _ref_commutation_matrix(strings: list[str]) -> np.ndarray:
    m = len(strings)
    mat = np.ones((m, m), dtype=bool)
    for i in range(m):
        si = strings[i]
        for j in range(i + 1, m):
            sj = strings[j]
            anti = sum(1 for a, b in zip(si, sj) if a != "I" and b != "I" and a != b)
            c = (anti % 2) == 0
            mat[i, j] = c
            mat[j, i] = c
    return mat


def _ref_qwc_matrix(strings: list[str]) -> np.ndarray:
    m = len(strings)
    mat = np.ones((m, m), dtype=bool)
    for i in range(m):
        si = strings[i]
        for j in range(i + 1, m):
            sj = strings[j]
            ok = all(a == "I" or b == "I" or a == b for a, b in zip(si, sj))
            mat[i, j] = ok
            mat[j, i] = ok
    return mat


def _ref_qwc_sorted_insertion(strings: list[str], coeffs: np.ndarray) -> list[list[int]]:
    order = sorted(range(len(strings)), key=lambda i: -abs(coeffs[i]))
    groups: list[list[int]] = []
    for idx in order:
        s = strings[idx]
        placed = False
        for g in groups:
            if all(
                all(a == "I" or b == "I" or a == b for a, b in zip(s, strings[member]))
                for member in g
            ):
                g.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
    return groups


def _ref_pauli_multiply_strings(
    paulis_a: list[str],
    coeffs_a: np.ndarray,
    paulis_b: list[str],
    coeffs_b: np.ndarray,
) -> dict[str, complex]:
    mul_table = {
        ("I", "I"): ("I", 1),
        ("I", "X"): ("X", 1),
        ("I", "Y"): ("Y", 1),
        ("I", "Z"): ("Z", 1),
        ("X", "I"): ("X", 1),
        ("Y", "I"): ("Y", 1),
        ("Z", "I"): ("Z", 1),
        ("X", "X"): ("I", 1),
        ("Y", "Y"): ("I", 1),
        ("Z", "Z"): ("I", 1),
        ("X", "Y"): ("Z", 1j),
        ("Y", "X"): ("Z", -1j),
        ("Y", "Z"): ("X", 1j),
        ("Z", "Y"): ("X", -1j),
        ("Z", "X"): ("Y", 1j),
        ("X", "Z"): ("Y", -1j),
    }
    acc: dict[str, complex] = {}
    for sa, ca in zip(paulis_a, coeffs_a):
        for sb, cb in zip(paulis_b, coeffs_b):
            phase: complex = 1.0
            chars = []
            for a, b in zip(sa, sb):
                ch, ph = mul_table[(a, b)]
                chars.append(ch)
                phase *= ph
            key = "".join(chars)
            acc[key] = acc.get(key, 0.0j) + ca * cb * phase
    return {k: v for k, v in acc.items() if abs(v) > 1e-15}


# ---------------------------------------------------------------------------
# 1. Strict Lazy Imports
# ---------------------------------------------------------------------------


def test_strict_lazy_imports_no_heavy_ml_frameworks():
    code = (
        "import sys, openqml, openqml.sim, openqml.sim.sparse_pauli\n"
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


# ---------------------------------------------------------------------------
# 2. Symplectic Pauli Algebra & Product / Commutator Exactness
# ---------------------------------------------------------------------------


def test_single_qubit_pauli_products_all_16_pairs():
    labels = ("I", "X", "Y", "Z")
    for a, b in itertools.product(labels, repeat=2):
        sa = SparsePauliSum.from_pauli_strings([a])
        sb = SparsePauliSum.from_pauli_strings([b])
        prod = sa @ sb
        expected = _PAULI_MATS[a] @ _PAULI_MATS[b]
        assert np.max(np.abs(prod.to_dense_matrix() - expected)) < 1e-14


@pytest.mark.parametrize("num_qubits", [3, 5])
def test_multi_qubit_pauli_product_commutator_anticommutator_exact(num_qubits: int):
    rng = np.random.default_rng(100 + num_qubits)
    pa, ca = _random_pauli_strings(rng, num_qubits, 18, p_id=0.4)
    pb, cb = _random_pauli_strings(rng, num_qubits, 15, p_id=0.4)
    ca_cplx = ca + 1j * rng.normal(size=len(ca))
    cb_cplx = cb + 1j * rng.normal(size=len(cb))

    sa = SparsePauliSum.from_pauli_strings(pa, ca_cplx)
    sb = SparsePauliSum.from_pauli_strings(pb, cb_cplx)

    mat_a = _dense_sum_matrix(pa, ca_cplx)
    mat_b = _dense_sum_matrix(pb, cb_cplx)

    assert np.max(np.abs((sa @ sb).to_dense_matrix() - (mat_a @ mat_b))) < 1e-13
    assert np.max(np.abs(sa.commutator(sb).to_dense_matrix() - (mat_a @ mat_b - mat_b @ mat_a))) < 1e-13
    assert (
        np.max(np.abs(sa.anticommutator(sb).to_dense_matrix() - (mat_a @ mat_b + mat_b @ mat_a)))
        < 1e-13
    )
    assert np.max(np.abs(sa.adjoint().to_dense_matrix() - mat_a.conj().T)) < 1e-14
    assert np.max(np.abs((sa + sb).to_dense_matrix() - (mat_a + mat_b))) < 1e-13
    assert np.max(np.abs((sa - sb).to_dense_matrix() - (mat_a - mat_b))) < 1e-13
    assert np.max(np.abs((2.5 * sa).to_dense_matrix() - (2.5 * mat_a))) < 1e-13


def test_pauli_product_masks_vectorized_broadcast():
    xa = np.array([0b01, 0b11, 0b10], dtype=np.uint64)
    za = np.array([0b00, 0b10, 0b11], dtype=np.uint64)
    xb = np.array([0b11, 0b01, 0b00], dtype=np.uint64)
    zb = np.array([0b01, 0b11, 0b10], dtype=np.uint64)
    xc, zc, ph = pauli_product_masks(xa, za, xb, zb)
    for i in range(3):
        a = SparsePauliSum.from_masks(2, [xa[i]], [za[i]], [1.0])
        b = SparsePauliSum.from_masks(2, [xb[i]], [zb[i]], [1.0])
        c = SparsePauliSum.from_masks(2, [xc[i]], [zc[i]], [ph[i]])
        assert np.max(np.abs((a @ b).to_dense_matrix() - c.to_dense_matrix())) < 1e-14


def test_sparse_pauli_sum_roundtrip_and_validation():
    h = oq.Hamiltonian((oq.PauliString("IXYZ", 0.5), oq.PauliString("ZZII", -1.25)))
    sps = SparsePauliSum.from_hamiltonian(h)
    assert sps.to_pauli_strings() == ("IXYZ", "ZZII")
    h_back = sps.to_hamiltonian()
    assert h_back == h

    sh = oq.SparseHamiltonian(
        (oq.SparsePauliString(6, {0: "X", 5: "Z"}, 0.7), oq.SparsePauliString(6, {2: "Y"}, -0.3))
    )
    sps2 = SparsePauliSum.from_hamiltonian(sh)
    assert sps2.to_pauli_strings() == ("XIIIIZ", "IIYIII")

    with pytest.raises(ValidationError):
        SparsePauliSum.from_pauli_strings(["IX", "XYZ"])
    with pytest.raises(ValidationError):
        SparsePauliSum.from_pauli_strings(["IQ"])
    with pytest.raises(ValidationError):
        SparsePauliSum(65, np.zeros(1, dtype=np.uint64), np.zeros(1, dtype=np.uint64), np.ones(1))


# ---------------------------------------------------------------------------
# 3. Commutation Matrices & Observable Grouping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits,num_terms", [(6, 40), (12, 80)])
def test_commutation_and_qwc_matrices_exact(num_qubits: int, num_terms: int):
    rng = np.random.default_rng(77 + num_qubits)
    strings, coeffs = _random_pauli_strings(rng, num_qubits, num_terms, p_id=0.55)
    sps = SparsePauliSum.from_pauli_strings(strings, coeffs)

    assert np.array_equal(sps.commutation_matrix(), _ref_commutation_matrix(strings))
    assert np.array_equal(sps.qwc_matrix(), _ref_qwc_matrix(strings))
    assert np.array_equal(
        pauli_commutation_matrix(sps.x_masks, sps.z_masks), sps.commutation_matrix()
    )
    assert np.array_equal(pauli_qwc_matrix(sps.x_masks, sps.z_masks), sps.qwc_matrix())


@pytest.mark.parametrize("mode", ["qwc", "commuting"])
@pytest.mark.parametrize("strategy", ["sorted_insertion", "lf"])
def test_group_pauli_terms_valid_cliques_and_exact_sum(mode: str, strategy: str):
    rng = np.random.default_rng(2026)
    num_qubits = 6
    strings, coeffs = _random_pauli_strings(rng, num_qubits, 60, p_id=0.5)
    sps = SparsePauliSum.from_pauli_strings(strings, coeffs)

    groups = group_pauli_terms(sps, mode=mode, strategy=strategy)
    flat = [idx for grp in groups for idx in grp]
    assert sorted(flat) == list(range(len(sps)))

    compat = sps.qwc_matrix() if mode == "qwc" else sps.commutation_matrix()
    for grp in groups:
        sub = compat[np.ix_(grp, grp)]
        assert bool(np.all(sub)), f"Invalid non-commuting clique in mode={mode}, strategy={strategy}"

    psi = rng.normal(size=1 << num_qubits) + 1j * rng.normal(size=1 << num_qubits)
    psi /= np.linalg.norm(psi)
    full_exp = sps.expectation_value(psi)
    grouped = sps.group_commuting(mode=mode, strategy=strategy)
    grouped_sum = sum(g.expectation_value(psi) for g in grouped)
    assert abs(full_exp - grouped_sum) < 1e-13


def test_qwc_sorted_insertion_matches_reference_partition():
    rng = np.random.default_rng(314)
    strings, coeffs = _random_pauli_strings(rng, 10, 80, p_id=0.6)
    sps = SparsePauliSum.from_pauli_strings(strings, coeffs)
    fast_groups = group_pauli_terms(sps, mode="qwc", strategy="sorted_insertion")
    ref_groups = _ref_qwc_sorted_insertion(strings, coeffs)
    assert fast_groups == ref_groups


# ---------------------------------------------------------------------------
# 4. Matrix-Free Statevector Action & Expectation Value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits", [3, 5, 7])
def test_matrix_free_apply_and_expectation_exact_1d_and_batched(num_qubits: int):
    rng = np.random.default_rng(500 + num_qubits)
    # Include diagonal Z-terms (> num_qubits to trigger FWHT path) + off-diagonal terms
    z_strings = ["".join(rng.choice(["I", "Z"], size=num_qubits)) for _ in range(num_qubits + 8)]
    off_strings, off_coeffs = _random_pauli_strings(rng, num_qubits, 25, p_id=0.45)
    # Deliberately add repeated x_masks with different z_masks to test fused x-mask grouping
    strings = z_strings + off_strings + [off_strings[0].replace("I", "Z", 1)]
    coeffs = np.concatenate(
        (rng.normal(size=len(z_strings)), off_coeffs, np.array([0.37]))
    ) + 0.25j * rng.normal(size=len(z_strings) + len(off_coeffs) + 1)

    sps = SparsePauliSum.from_pauli_strings(strings, coeffs)
    dense_h = _dense_sum_matrix(strings, coeffs)

    dim = 1 << num_qubits
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)

    act = apply_pauli_sum_to_statevector(sps, psi)
    assert np.max(np.abs(act - (dense_h @ psi))) < 1e-13

    exp_val = pauli_expectation_value(sps, psi)
    ref_exp = complex(np.vdot(psi, dense_h @ psi))
    assert abs(exp_val - ref_exp) < 1e-13

    # Batched (B, 2^n) statevectors
    batch_psi = rng.normal(size=(4, dim)) + 1j * rng.normal(size=(4, dim))
    batch_psi /= np.linalg.norm(batch_psi, axis=-1, keepdims=True)
    batch_act = sps.apply_to_statevector(batch_psi)
    ref_batch_act = (dense_h @ batch_psi.T).T
    assert np.max(np.abs(batch_act - ref_batch_act)) < 1e-13

    batch_exp = sps.expectation_value(batch_psi)
    ref_batch_exp = np.einsum("bi,bi->b", batch_psi.conj(), ref_batch_act)
    assert np.max(np.abs(batch_exp - ref_batch_exp)) < 1e-13


def test_matrix_free_matches_openqml_expectation():
    c = oq.Circuit(5).h(0).ry(0.73, 1).rx(-0.41, 2).cx(0, 1).cx(1, 2).rz(0.9, 3).cx(2, 4).ry(0.5, 4)
    sv = oq.statevector(c)
    h = oq.Hamiltonian(
        (
            oq.PauliString("XIZYI", 0.6),
            oq.PauliString("ZZIIZ", -0.45),
            oq.PauliString("IYYXI", 0.31),
            oq.PauliString("IIIII", 0.12),
        )
    )
    assert abs(pauli_expectation_value(h, sv).real - oq.expectation(c, h)) < 1e-13


# ---------------------------------------------------------------------------
# 5. SparsePauliPlan Bit-Packed vs Bigint Reference & FWHT / Walsh Exactness
# ---------------------------------------------------------------------------


def test_sparse_pauli_plan_bitpacked_matches_bigint_reference():
    rng = np.random.default_rng(1234)
    n = 6
    b = oq.CircuitBuilder(n)
    for layer in range(3):
        for q in range(n):
            b.ry(float(rng.normal(0, 0.35)), q).rz(float(rng.normal(0, 0.25)), q)
            if layer == 0:
                b.amplitude_damping(0.08, q)
            elif layer == 1:
                b.phase_damping(0.06, q)
            else:
                b.depolarizing(0.04, q)
        for q in range(layer % 2, n - 1, 2):
            b.cx(q, q + 1)
    c = b.build()
    obs = (
        oq.PauliString("ZZIIII", 0.7),
        oq.Hamiltonian((oq.PauliString("IXYZII", 0.5), oq.PauliString("IIZZII", -0.3))),
    )
    plan = SparsePauliPlan(
        c, obs, max_terms=512, coefficient_cutoff=1e-4, max_error=2.0, max_work=5_000_000
    )
    res_fast = plan.evaluate()

    # Force bigint reference path on the exact same plan
    work = 0

    def charge(amount):
        nonlocal work
        work += amount

    res_ref = plan._evaluate_bigint({}, charge, lambda: work)
    assert np.max(np.abs(res_fast.values - res_ref.values)) < 1e-13
    assert np.max(np.abs(res_fast.error_bounds - res_ref.error_bounds)) < 1e-13
    assert res_fast.peak_terms == res_ref.peak_terms
    assert res_fast.discarded_terms == res_ref.discarded_terms


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_radix4_fwht_and_walsh_decompose_exact(n: int):
    rng = np.random.default_rng(900 + n)
    dim = 1 << n
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    hn = np.array([[1.0]], dtype=np.float64)
    for _ in range(n):
        hn = np.kron(hn, h1)

    x_real = rng.normal(size=dim)
    assert np.max(np.abs(fast_hadamard_transform(x_real, normalize="none") - hn @ x_real)) < 1e-13
    assert (
        np.max(
            np.abs(fast_hadamard_transform(x_real, normalize="unitary") - (hn @ x_real) / np.sqrt(dim))
        )
        < 1e-13
    )

    x_cplx = rng.normal(size=(3, dim)) + 1j * rng.normal(size=(3, dim))
    out_c = fast_hadamard_transform(x_cplx, normalize="inverse")
    assert np.max(np.abs(out_c - (x_cplx @ hn.T) / dim)) < 1e-13

    dec = walsh_pauli_z_decompose(x_real, tol=1e-12)
    assert dec["reconstruction_error"] < 1e-13
    assert dec["num_qubits"] == n


# ---------------------------------------------------------------------------
# 6. Wall-Clock Performance Benchmarks (Bit-Packed vs Naive Reference)
# ---------------------------------------------------------------------------


def _median_time(fn, runs: int = 3) -> float:
    fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def test_perf_benchmark_qwc_grouping_speedup():
    rng = np.random.default_rng(42)
    strings, coeffs = _random_pauli_strings(rng, 14, 300, p_id=0.65)
    sps = SparsePauliSum.from_pauli_strings(strings, coeffs)

    t_ref = _median_time(lambda: _ref_qwc_sorted_insertion(strings, coeffs), runs=3)
    t_opt = _median_time(
        lambda: group_pauli_terms(sps, mode="qwc", strategy="sorted_insertion"), runs=3
    )
    assert t_opt < t_ref


def test_perf_benchmark_pauli_product_speedup():
    rng = np.random.default_rng(43)
    pa, ca = _random_pauli_strings(rng, 10, 60, p_id=0.5)
    pb, cb = _random_pauli_strings(rng, 10, 60, p_id=0.5)
    sa = SparsePauliSum.from_pauli_strings(pa, ca)
    sb = SparsePauliSum.from_pauli_strings(pb, cb)

    t_ref = _median_time(lambda: _ref_pauli_multiply_strings(pa, ca, pb, cb), runs=3)
    t_opt = _median_time(lambda: sa @ sb, runs=3)
    assert t_opt < t_ref


def test_perf_benchmark_sparse_pauli_plan_speedup():
    rng = np.random.default_rng(44)
    n = 8
    b = oq.CircuitBuilder(n)
    for layer in range(3):
        for q in range(n):
            b.ry(float(rng.normal(0, 0.35)), q)
            b.amplitude_damping(0.05, q)
        for q in range(layer % 2, n - 1, 2):
            b.cx(q, q + 1)
    c = b.build()
    h = oq.Hamiltonian(tuple(oq.PauliString("I" * q + "ZZ" + "I" * (n - 2 - q), 0.5) for q in range(n - 1)))
    plan = SparsePauliPlan(
        c, (h,), max_terms=2048, coefficient_cutoff=1e-4, max_error=2.0, max_work=10_000_000
    )

    def run_ref():
        work = 0

        def charge(amount):
            nonlocal work
            work += amount

        return plan._evaluate_bigint({}, charge, lambda: work)

    t_ref = _median_time(run_ref, runs=3)
    t_opt = _median_time(plan.evaluate, runs=3)
    assert t_opt < t_ref
