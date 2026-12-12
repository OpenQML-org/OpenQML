"""Correctness and performance tests for symmetry-preserving subspace simulation."""

from __future__ import annotations

import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit, Parameter
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from openqml.sim.subspace_sim import (
    _SECTOR_CACHE,
    CheckpointStatevectorSimulator,
    SubspaceSimConfig,
    SymmetrySubspaceSimulator,
    _combinadic_rank,
    _generate_subspace_basis,
    _get_sector,
    _pascal_table,
)


def _reference_gosper_basis(n: int, k: int) -> np.ndarray:
    """Reference sorted fixed-Hamming-weight basis via Gosper's hack."""
    dim = math.comb(n, k)
    if k == 0:
        return np.zeros(1, dtype=np.uint64)
    if k == n:
        return np.array([(1 << n) - 1], dtype=np.uint64)
    basis = np.empty(dim, dtype=np.uint64)
    cur = (1 << k) - 1
    limit = 1 << n
    idx = 0
    while cur < limit:
        basis[idx] = cur
        idx += 1
        c = cur & -cur
        r = cur + c
        cur = (((r ^ cur) >> 2) // c) | r
    return basis


def _givens_matrix(theta: float, phi: float = 0.0) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s * np.exp(-1j * phi), 0.0],
            [0.0, s * np.exp(1j * phi), c, 0.0],
            [0.0, 0.0, 0.0, np.exp(-1j * phi)],
        ],
        dtype=np.complex128,
    )


def _full_expectation(state: np.ndarray, observable) -> float:
    """Exact full-Hilbert-space expectation <state|H|state> for reference."""
    n = int(round(math.log2(state.size)))
    idx = np.arange(state.size, dtype=np.int64)
    total = 0.0
    for term in _pauli_terms(observable):
        coeff = float(term.coefficient)
        if coeff == 0.0:
            continue
        word = _dense_word(term)
        flip_mask = 0
        z_mask = 0
        y_count = 0
        for q, p in enumerate(word):
            bit = 1 << (n - 1 - q)
            if p == "X":
                flip_mask |= bit
            elif p == "Z":
                z_mask |= bit
            elif p == "Y":
                flip_mask |= bit
                z_mask |= bit
                y_count += 1
        dst = idx ^ flip_mask
        sign = np.ones(state.size, dtype=np.float64)
        if z_mask:
            bits = idx & z_mask
            parity = np.zeros(state.size, dtype=np.int64)
            tmp = bits.copy()
            while np.any(tmp):
                parity ^= tmp & 1
                tmp >>= 1
            sign = np.where(parity != 0, -1.0, 1.0)
        phase = (1j) ** y_count
        val = np.sum(np.conj(state[dst]) * state * sign) * phase
        total += coeff * float(np.real(val))
    return total


def _build_chemistry_circuit(n: int, layers: int = 2, seed: int = 123) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    pidx = 0
    for layer in range(layers):
        for q in range(n):
            p = Parameter(f"rz_{pidx}")
            pidx += 1
            c = c.rz(p, q)
        offset = layer % 2
        for q in range(offset, n - 1, 2):
            mat = _givens_matrix(float(rng.uniform(0.1, 1.4)), float(rng.uniform(-0.5, 0.5)))
            c = c.unitary(mat, q, q + 1)
            p2 = Parameter(f"rzz_{pidx}")
            pidx += 1
            c = c.rzz(p2, q, q + 1)
        for q in range(1 - offset, n - 1, 2):
            c = c.iswap(q, q + 1)
            p3 = Parameter(f"cp_{pidx}")
            pidx += 1
            c = c.cp(p3, q, q + 1)
            c = c.swap(q, q + 1)
    return c


def _build_jw_hamiltonian(n: int, sparse: bool = False):
    terms = []
    for i in range(n):
        c = -0.35 + 0.04 * i
        if sparse:
            terms.append(SparsePauliString(n, ((i, "Z"),), c))
        else:
            w = ["I"] * n
            w[i] = "Z"
            terms.append(PauliString("".join(w), c))
    for i in range(n - 1):
        c = 0.22 - 0.01 * i
        if sparse:
            terms.append(SparsePauliString(n, ((i, "Z"), (i + 1, "Z")), c))
        else:
            w = ["I"] * n
            w[i] = "Z"
            w[i + 1] = "Z"
            terms.append(PauliString("".join(w), c))
    for i in range(n - 1):
        for p in ("X", "Y"):
            if sparse:
                terms.append(SparsePauliString(n, ((i, p), (i + 1, p)), -0.5))
            else:
                w = ["I"] * n
                w[i] = p
                w[i + 1] = p
                terms.append(PauliString("".join(w), -0.5))
    for i in range(n - 2):
        for p in ("X", "Y"):
            if sparse:
                terms.append(SparsePauliString(n, ((i, p), (i + 1, "Z"), (i + 2, p)), -0.15))
            else:
                w = ["I"] * n
                w[i] = p
                w[i + 1] = "Z"
                w[i + 2] = p
                terms.append(PauliString("".join(w), -0.15))
    for i in range(0, min(n - 3, 4)):
        for pat, sign in (
            ("XXXX", 1),
            ("XXYY", -1),
            ("XYXY", 1),
            ("XYYX", 1),
            ("YXXY", 1),
            ("YXYX", 1),
            ("YYXX", -1),
            ("YYYY", 1),
        ):
            c = 0.05 * sign
            if sparse:
                sites = tuple((i + d, pat[d]) for d in range(4))
                terms.append(SparsePauliString(n, sites, c))
            else:
                w = ["I"] * n
                for d in range(4):
                    w[i + d] = pat[d]
                terms.append(PauliString("".join(w), c))
    return SparseHamiltonian(tuple(terms)) if sparse else Hamiltonian(tuple(terms))


@pytest.mark.parametrize(
    "n,k",
    [
        (1, 0),
        (1, 1),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (4, 4),
        (8, 3),
        (8, 5),
        (10, 5),
        (12, 4),
        (12, 8),
    ],
)
def test_basis_and_combinadic_rank_exact(n: int, k: int) -> None:
    basis = _generate_subspace_basis(n, k)
    ref = _reference_gosper_basis(n, k)
    assert basis.dtype == np.uint64
    np.testing.assert_array_equal(basis, ref)

    pascal = _pascal_table(n, k)
    ranks = _combinadic_rank(basis, pascal, k)
    np.testing.assert_array_equal(ranks, np.arange(math.comb(n, k), dtype=np.int64))


def test_combinadic_rank_64bit_msb() -> None:
    n, k = 64, 2
    basis = _generate_subspace_basis(n, k)
    assert basis.size == math.comb(64, 2)
    assert int(basis[-1]) == ((1 << 63) | (1 << 62))
    pascal = _pascal_table(n, k)
    ranks = _combinadic_rank(basis, pascal, k)
    np.testing.assert_array_equal(ranks, np.arange(basis.size, dtype=np.int64))


def test_sector_pair_hop_correspondence() -> None:
    n, k = 10, 4
    sector = _get_sector(n, k)
    basis = sector.basis
    for q0, q1 in [(0, 1), (1, 0), (0, 9), (9, 0), (3, 7), (7, 3)]:
        idx_01, idx_10 = sector.get_pair_hop(q0, q1)
        bit0 = np.uint64(1 << (n - 1 - q0))
        bit1 = np.uint64(1 << (n - 1 - q1))
        assert idx_01.size == math.comb(n - 2, k - 1)
        assert idx_10.size == idx_01.size
        np.testing.assert_array_equal(basis[idx_01] ^ (bit0 | bit1), basis[idx_10])
        assert np.all((basis[idx_01] & bit0) == 0)
        assert np.all((basis[idx_01] & bit1) != 0)


@pytest.mark.parametrize("n,occ", [(6, (0, 2)), (6, (0, 1, 3, 4, 5)), (6, ()), (6, (0, 1, 2, 3, 4, 5)), (10, (0, 2, 5, 8))])
def test_subspace_matches_full_hilbert_space_machine_precision(n: int, occ: tuple[int, ...]) -> None:
    rng = np.random.default_rng(100 + n * 10 + len(occ))
    # Build a rich U(1)-conserving circuit covering all native gates, reversed pairs, and global phase.
    u1_1q = np.diag([np.exp(0.31j), np.exp(-0.77j)])
    c = Circuit(n, global_phase=0.42)
    for q in range(n):
        c = c.rz(float(rng.uniform(-1.5, 1.5)), q)
    c = c.z(0).s(1 % n).sdg(2 % n).t(3 % n).tdg(4 % n).p(0.63, 5 % n)
    c = c.unitary(u1_1q, 0)
    c = c.cz(0, 1).cp(0.45, 1, 2).rzz(-0.37, 0, n - 1)
    c = c.rzz(0.51, n - 2, n - 1)
    c = c.unitary(_givens_matrix(0.73, 0.29), 0, 1)
    c = c.unitary(_givens_matrix(-0.61, -0.44), n - 1, n - 2)
    c = c.iswap(1, 2).swap(0, n - 1)
    c = c.barrier()
    for q in range(n - 1):
        c = c.rz(float(rng.uniform(-1.0, 1.0)), q)
        c = c.rzz(float(rng.uniform(-1.0, 1.0)), q, q + 1)
    c = c.unitary(_givens_matrix(0.55, -0.2), 2, 3)

    # Full-Hilbert-space reference: prepare |occ> with X gates then append same U(1) gates.
    full_prep = Circuit(n, global_phase=0.42)
    for q in occ:
        full_prep = full_prep.x(q)
    for op in c.operations:
        full_prep = full_prep.append(op)

    full_sim = CheckpointStatevectorSimulator()
    psi_full = full_sim.statevector(full_prep)

    # Observables: real JW Hamiltonian, sparse JW Hamiltonian, complex XY-YX, identity + odd-flip.
    h_dense = _build_jw_hamiltonian(n, sparse=False)
    h_sparse = _build_jw_hamiltonian(n, sparse=True)
    w_xy = ["I"] * n
    w_xy[0], w_xy[1] = "X", "Y"
    w_yx = ["I"] * n
    w_yx[0], w_yx[1] = "Y", "X"
    w_odd = ["I"] * n
    w_odd[0] = "X"
    h_complex = Hamiltonian(
        (
            PauliString("I" * n, 1.25),
            PauliString("".join(w_xy), 0.7),
            PauliString("".join(w_yx), -0.4),
            PauliString("".join(w_odd), 0.9),
        )
    )

    sub_sim = SymmetrySubspaceSimulator()
    report = sub_sim.simulate(
        c,
        initial_occupation=occ,
        observables=(h_dense, h_sparse, h_complex),
    )
    psi_expanded = sub_sim.expand_statevector(report)

    assert np.max(np.abs(psi_expanded - psi_full)) < 1e-13
    for ob, sub_val in zip((h_dense, h_sparse, h_complex), report.expectations):
        ref_val = _full_expectation(psi_full, ob)
        assert abs(sub_val - ref_val) < 1e-13


def test_subspace_bitstring_occupation_and_complex64() -> None:
    c = Circuit(4)
    c = c.rz(0.4, 0).rz(-0.2, 1).rzz(0.3, 0, 1).iswap(1, 2).cp(0.5, 2, 3)
    h = _build_jw_hamiltonian(4, sparse=True)

    sim64 = SymmetrySubspaceSimulator(SubspaceSimConfig(dtype="complex64"))
    sim128 = SymmetrySubspaceSimulator(SubspaceSimConfig(dtype="complex128"))

    r64 = sim64.simulate(c, initial_occupation="1010", observables=h)
    r128 = sim128.simulate(c, initial_occupation=(0, 2), observables=h)

    assert r64.statevector_subspace.dtype == np.complex64
    assert r128.statevector_subspace.dtype == np.complex128
    assert np.max(np.abs(r64.statevector_subspace - r128.statevector_subspace)) < 1e-5
    assert abs(r64.expectations[0] - r128.expectations[0]) < 1e-5


def test_subspace_validation_errors() -> None:
    sim = SymmetrySubspaceSimulator()
    bad_gate = Circuit(2).h(0)
    with pytest.raises(ValidationError):
        sim.simulate(bad_gate, initial_occupation=(0,))

    bad_1q = Circuit(2).unitary(np.array([[0.0, 1.0], [1.0, 0.0]]), 0)
    with pytest.raises(ValidationError):
        sim.simulate(bad_1q, initial_occupation=(0,))

    bad_2q = Circuit(2).unitary(
        np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        ),
        0,
        1,
    )
    with pytest.raises(ValidationError):
        sim.simulate(bad_2q, initial_occupation=(0,))


def test_checkpointed_adjoint_vjp_matches_finite_difference() -> None:
    p0, p1, p2 = Parameter("p0"), Parameter("p1"), Parameter("p2")
    c = Circuit(3).ry(p0, 0).cx(0, 1).rz(p1, 1).cx(1, 2).rx(p2, 2)
    h = Hamiltonian((PauliString("ZZI", 0.7), PauliString("IXX", -0.4), PauliString("ZIZ", 0.3)))
    sim = CheckpointStatevectorSimulator(SubspaceSimConfig(segments=2))
    point = {"p0": 0.35, "p1": -0.62, "p2": 0.91}

    grad = sim.adjoint_vjp_checkpointed(c, h, point)[0]
    eps = 1e-6
    fd = np.zeros(3)
    for idx, name in enumerate(("p0", "p1", "p2")):
        plus = dict(point)
        minus = dict(point)
        plus[name] += eps
        minus[name] -= eps
        e_plus = _full_expectation(sim.statevector(c, plus), h)
        e_minus = _full_expectation(sim.statevector(c, minus), h)
        fd[idx] = (e_plus - e_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad, fd, atol=1e-7, rtol=1e-7)


def test_strict_lazy_imports_subprocess() -> None:
    env = dict(os.environ)
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, openqml, openqml.sim, openqml.sim.subspace_sim; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly loaded: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_perf_basis_and_vqe_subspace_benchmark() -> None:
    # 1. Vectorized basis generation vs pure-Python Gosper reference.
    t_ref = []
    t_opt = []
    for _ in range(5):
        t0 = time.perf_counter()
        b_ref = _reference_gosper_basis(16, 8)
        t_ref.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        b_opt = _generate_subspace_basis(16, 8)
        t_opt.append(time.perf_counter() - t0)
    np.testing.assert_array_equal(b_opt, b_ref)
    assert statistics.median(t_opt) < statistics.median(t_ref) * 0.25

    # 2. Repeated chemistry VQE evaluations with cached sector and compiled observable.
    n, k = 12, 6
    c = _build_chemistry_circuit(n, layers=3)
    h = _build_jw_hamiltonian(n, sparse=False)
    occ = tuple(range(k))
    rng = np.random.default_rng(7)
    pnames = list(c.parameters)
    bindings_list = [{name: float(rng.uniform(-1.0, 1.0)) for name in pnames} for _ in range(20)]

    sim = SymmetrySubspaceSimulator()
    _SECTOR_CACHE.clear()
    cold_vals = [sim.simulate(c, initial_occupation=occ, observables=h, bindings=b).expectations[0] for b in bindings_list]
    t0 = time.perf_counter()
    warm_vals = [sim.simulate(c, initial_occupation=occ, observables=h, bindings=b).expectations[0] for b in bindings_list]
    warm_ms = (time.perf_counter() - t0) * 1000.0

    np.testing.assert_allclose(warm_vals, cold_vals, atol=1e-14, rtol=1e-14)
    assert warm_ms < 250.0
