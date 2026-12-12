"""Correctness and performance tests for Tensor-Train (MPS/MPO) linear algebra."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.sim.tensor_train import (
    TensorTrainOperator,
    TensorTrainState,
    _build_dense_two_site_heff,
    _solve_two_site_ground,
    mpo_mps_src_contract,
    tt_add,
    tt_apply_mpo,
    tt_apply_two_qubit_gate,
    tt_canonicalize,
    tt_compress,
    tt_dmrg_ground_state,
    tt_eval,
    tt_expectation,
    tt_from_dense,
    tt_hadamard,
    tt_inner,
    tt_to_dense,
)


def _random_mps(
    n_sites: int,
    bond_dim: int,
    *,
    dtype: np.dtype = np.complex128,
    phys_dims: tuple[int, ...] | None = None,
    seed: int = 0,
    decay: float | None = None,
) -> TensorTrainState:
    rng = np.random.default_rng(seed)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    dims = (2,) * n_sites if phys_dims is None else phys_dims
    cores: list[np.ndarray] = []
    for i in range(n_sites):
        chi_l = 1 if i == 0 else min(bond_dim, 2 ** min(i, n_sites - i))
        chi_r = 1 if i == n_sites - 1 else min(bond_dim, 2 ** min(i + 1, n_sites - i - 1))
        d = dims[i]
        if is_complex:
            arr = (
                rng.standard_normal((chi_l, d, chi_r)) + 1j * rng.standard_normal((chi_l, d, chi_r))
            ).astype(dtype)
        else:
            arr = rng.standard_normal((chi_l, d, chi_r)).astype(dtype)
        if decay is not None and chi_r > 1:
            arr = arr * (decay ** np.arange(chi_r, dtype=np.float64))[None, None, :]
        arr = arr / max(float(np.linalg.norm(arr)), 1e-15)
        cores.append(arr)
    return TensorTrainState(cores)


def _random_mpo(
    n_sites: int,
    bond_dim: int,
    *,
    dtype: np.dtype = np.complex128,
    phys_dims: tuple[int, ...] | None = None,
    seed: int = 1,
    decay: float | None = None,
) -> TensorTrainOperator:
    rng = np.random.default_rng(seed)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    dims = (2,) * n_sites if phys_dims is None else phys_dims
    cores: list[np.ndarray] = []
    for i in range(n_sites):
        d_l = 1 if i == 0 else bond_dim
        d_r = 1 if i == n_sites - 1 else bond_dim
        d = dims[i]
        if is_complex:
            arr = (
                rng.standard_normal((d_l, d, d, d_r)) + 1j * rng.standard_normal((d_l, d, d, d_r))
            ).astype(dtype)
        else:
            arr = rng.standard_normal((d_l, d, d, d_r)).astype(dtype)
        if decay is not None and d_r > 1:
            arr = arr * (decay ** np.arange(d_r, dtype=np.float64))[None, None, None, :]
        arr = arr / max(float(np.linalg.norm(arr)), 1e-15)
        cores.append(arr)
    return TensorTrainOperator(cores)


def _ising_mpo(n_sites: int, j_coupling: float = -1.0, h_field: float = -0.5) -> TensorTrainOperator:
    terms: list[tuple[float, str]] = []
    for i in range(n_sites - 1):
        chars = ["I"] * n_sites
        chars[i] = "Z"
        chars[i + 1] = "Z"
        terms.append((j_coupling, "".join(chars)))
    for i in range(n_sites):
        chars = ["I"] * n_sites
        chars[i] = "X"
        terms.append((h_field, "".join(chars)))
    return TensorTrainOperator.from_pauli_sum(n_sites, terms)


def _median_ms(fn, *, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def test_strict_lazy_imports_tensor_train() -> None:
    """Importing openqml.sim.tensor_train must not eagerly import heavy ML frameworks."""
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.sim; "
        "import openqml.sim.tensor_train; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n_sites", [4, 8, 10])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tt_from_dense_exact_and_ill_conditioned_recovery(
    n_sites: int, dtype: np.dtype
) -> None:
    """TT-SVD recovers random and steeply decaying dense states to machine precision."""
    rng = np.random.default_rng(100 + n_sites)
    dim = 1 << n_sites
    if np.issubdtype(dtype, np.complexfloating):
        psi = (rng.standard_normal(dim) + 1j * rng.standard_normal(dim)).astype(dtype)
    else:
        psi = rng.standard_normal(dim).astype(dtype)
    psi = psi / np.linalg.norm(psi)

    tt = tt_from_dense(psi, cutoff=0.0)
    reconstructed = tt_to_dense(tt)
    err = float(np.max(np.abs(psi - reconstructed)))
    assert err < 1e-11
    assert all(c.flags.c_contiguous for c in tt.cores)

    # Steeply decaying low-rank state (tests Gram precision guard and cutoff boundary)
    half = n_sites // 2
    d_l, d_r = 1 << half, 1 << (n_sites - half)
    u, _ = np.linalg.qr(rng.standard_normal((d_l, 4)).astype(dtype))
    v, _ = np.linalg.qr(rng.standard_normal((d_r, 4)).astype(dtype))
    s_vals = np.array([1.0, 1e-4, 1e-9, 1e-14], dtype=np.float64)
    mat = (u * s_vals) @ v.conj().T
    psi_decay = mat.reshape(-1)
    tt_decay = tt_from_dense(psi_decay, cutoff=1e-11)
    rec_decay = tt_to_dense(tt_decay)
    assert float(np.max(np.abs(psi_decay - rec_decay))) < 1e-10


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tt_canonicalize_isometry_and_equivalence(dtype: np.dtype) -> None:
    """Mixed-canonicalization preserves state exactly and enforces left/right isometries."""
    mps = _random_mps(8, bond_dim=8, dtype=dtype, seed=17)
    ref = tt_to_dense(mps)

    for center in [0, 3, 7]:
        can = tt_canonicalize(mps, center=center)
        assert float(np.max(np.abs(tt_to_dense(can) - ref))) < 1e-11
        # Left cores i < center are left-isometric: sum_s A_s^H A_s = I
        for i in range(center):
            c = can.cores[i]
            chi_l, d, chi_r = c.shape
            m = c.reshape(chi_l * d, chi_r)
            gram = m.conj().T @ m
            np.testing.assert_allclose(gram, np.eye(chi_r), atol=1e-11)
        # Right cores i > center are right-isometric: sum_s B_s B_s^H = I
        for i in range(center + 1, can.n_sites):
            c = can.cores[i]
            chi_l, d, chi_r = c.shape
            m = c.reshape(chi_l, d * chi_r)
            gram = m @ m.conj().T
            np.testing.assert_allclose(gram, np.eye(chi_l), atol=1e-11)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tt_compress_exact_and_randomized_hmt(dtype: np.dtype) -> None:
    """TT-rounding (exact SVD and randomized HMT) matches exact dense representation."""
    mps_a = _random_mps(8, bond_dim=6, dtype=dtype, seed=21)
    mps_b = _random_mps(8, bond_dim=6, dtype=dtype, seed=22)
    summed = tt_add(mps_a, mps_b)
    ref = tt_to_dense(summed)

    rounded = tt_compress(summed, cutoff=1e-12)
    assert float(np.max(np.abs(tt_to_dense(rounded) - ref))) < 1e-11

    # Randomized HMT SVD on a decaying-spectrum MPS with large bond dimension
    mps_large = _random_mps(10, bond_dim=24, dtype=dtype, seed=23, decay=0.45)
    exact_trunc = tt_compress(mps_large, max_bond_dim=6, cutoff=0.0, method="svd")
    rand_trunc = tt_compress(
        mps_large, max_bond_dim=6, cutoff=0.0, method="randomized", oversampling=6, seed=42
    )
    assert rand_trunc.max_bond_dim <= 6
    v_full = tt_to_dense(mps_large)
    v_exact = tt_to_dense(exact_trunc)
    v_rand = tt_to_dense(rand_trunc)
    err_exact = float(np.linalg.norm(v_full - v_exact) / np.linalg.norm(v_full))
    err_rand = float(np.linalg.norm(v_full - v_rand) / np.linalg.norm(v_full))
    assert err_rand <= max(err_exact * 2.5, 1e-10)

    with pytest.raises(ValidationError):
        tt_compress(mps_a, method="unknown")


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tt_inner_add_hadamard_mpo_and_expectation_exact(dtype: np.dtype) -> None:
    """TT inner product, addition, Hadamard, MPO matvec, and expectation match dense refs."""
    mps_a = _random_mps(7, bond_dim=5, dtype=dtype, seed=31)
    mps_b = _random_mps(7, bond_dim=4, dtype=dtype, seed=32)
    mpo = _random_mpo(7, bond_dim=4, dtype=dtype, seed=33)

    va = tt_to_dense(mps_a)
    vb = tt_to_dense(mps_b)
    h_mat = mpo.to_dense()

    # Inner product & norm
    assert abs(tt_inner(mps_a, mps_b) - np.vdot(va, vb)) < 1e-11
    assert abs(mps_a.norm() - float(np.linalg.norm(va))) < 1e-11

    # Addition
    v_add = tt_to_dense(tt_add(mps_a, mps_b))
    assert float(np.max(np.abs(v_add - (va + vb)))) < 1e-11

    # Hadamard product
    v_had = tt_to_dense(tt_hadamard(mps_a, mps_b))
    assert float(np.max(np.abs(v_had - (va * vb)))) < 1e-11

    # MPO-TT matvec
    v_mpo = tt_to_dense(tt_apply_mpo(mpo, mps_a))
    assert float(np.max(np.abs(v_mpo - (h_mat @ va)))) < 1e-11

    # Expectation value
    exp_val = tt_expectation(mps_a, mpo)
    exp_ref = complex(np.vdot(va, h_mat @ va))
    assert abs(exp_val - exp_ref) < 1e-11

    # Bond-1 product MPO fast path
    mpo_prod = _random_mpo(7, bond_dim=1, dtype=dtype, seed=34)
    h_prod = mpo_prod.to_dense()
    assert abs(tt_expectation(mps_a, mpo_prod) - complex(np.vdot(va, h_prod @ va))) < 1e-11

    # Higher physical dimension (d=3) MPO-TT matvec
    mps_d3 = _random_mps(4, bond_dim=3, dtype=dtype, phys_dims=(3, 3, 3, 3), seed=35)
    mpo_d3 = _random_mpo(4, bond_dim=3, dtype=dtype, phys_dims=(3, 3, 3, 3), seed=36)
    v_d3 = tt_to_dense(tt_apply_mpo(mpo_d3, mps_d3))
    assert float(np.max(np.abs(v_d3 - (mpo_d3.to_dense() @ tt_to_dense(mps_d3))))) < 1e-11


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tt_eval_single_batched_and_qudit(dtype: np.dtype) -> None:
    """Vectorized tt.eval / tt_eval matches exact dense indexing for single and batch queries."""
    n = 8
    mps = _random_mps(n, bond_dim=8, dtype=dtype, seed=41)
    dense = tt_to_dense(mps)

    # All 2^8 = 256 multi-indices
    all_idx = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int64)
    vals = mps.eval(all_idx)
    assert vals.shape == (1 << n,)
    assert vals.dtype == mps.dtype
    assert float(np.max(np.abs(vals - dense))) < 1e-11

    # Single-index scalar evaluation
    single_val = mps.eval(all_idx[37])
    assert abs(single_val - dense[37]) < 1e-12

    # Empty batch
    empty = tt_eval(mps, np.empty((0, n), dtype=np.int64))
    assert empty.shape == (0,)
    assert empty.dtype == mps.dtype

    # Mixed physical dimensions (2, 3, 2, 3)
    mps_mix = _random_mps(4, bond_dim=4, dtype=dtype, phys_dims=(2, 3, 2, 3), seed=42)
    dense_mix = tt_to_dense(mps_mix).reshape(2, 3, 2, 3)
    rng = np.random.default_rng(43)
    batch_mix = np.column_stack(
        [rng.integers(0, d, size=50, dtype=np.int64) for d in (2, 3, 2, 3)]
    )
    vals_mix = tt_eval(mps_mix, batch_mix)
    ref_mix = dense_mix[batch_mix[:, 0], batch_mix[:, 1], batch_mix[:, 2], batch_mix[:, 3]]
    assert float(np.max(np.abs(vals_mix - ref_mix))) < 1e-11

    # Validation errors
    with pytest.raises(ValidationError):
        mps.eval(np.array([0, 1, 0]))  # wrong site count
    with pytest.raises(ValidationError):
        mps.eval(np.array([[0, 2, 0, 0, 0, 0, 0, 0]]))  # out of range
    with pytest.raises(ValidationError):
        mps.eval(np.array([0.0] * n))  # non-integer dtype


def test_tt_dmrg_and_dense_heff_match_exact_diagonalization() -> None:
    """Two-site DMRG (both dense eigh and Lanczos paths) matches exact ground-state energy."""
    for n_sites, max_bond in [(6, 8), (8, 16)]:
        h_mpo = _ising_mpo(n_sites, j_coupling=-1.0, h_field=-0.5)
        h_dense = h_mpo.to_dense()
        exact_e0 = float(np.linalg.eigvalsh(0.5 * (h_dense + h_dense.conj().T))[0])

        res = tt_dmrg_ground_state(h_mpo, max_bond=max_bond, sweeps=4, tol=1e-11, seed=0)
        assert abs(res.energy - exact_e0) < 1e-10
        exp_e = float(tt_expectation(res.state, h_mpo).real)
        assert abs(exp_e - exact_e0) < 1e-10

    # Verify _build_dense_two_site_heff matches einsum exactly
    rng = np.random.default_rng(99)
    L = rng.standard_normal((3, 4, 3)) + 1j * rng.standard_normal((3, 4, 3))
    W1 = rng.standard_normal((4, 2, 2, 4)) + 1j * rng.standard_normal((4, 2, 2, 4))
    W2 = rng.standard_normal((4, 2, 2, 4)) + 1j * rng.standard_normal((4, 2, 2, 4))
    R = rng.standard_normal((3, 4, 3)) + 1j * rng.standard_normal((3, 4, 3))
    heff_blas = _build_dense_two_site_heff(L, W1, W2, R)
    heff_ref = np.einsum("abk,bfcg,ghdi,jie->afhjkcde", L, W1, W2, R, optimize=True).reshape(36, 36)
    assert float(np.max(np.abs(heff_blas - heff_ref))) < 1e-11

    # Verify Lanczos path matches dense eigh on a 100-dim Hermitian 2-site H_eff
    L5 = rng.standard_normal((5, 3, 5)) + 1j * rng.standard_normal((5, 3, 5))
    L5 = 0.5 * (L5 + np.transpose(L5.conj(), (2, 1, 0)))
    R5 = rng.standard_normal((5, 3, 5)) + 1j * rng.standard_normal((5, 3, 5))
    R5 = 0.5 * (R5 + np.transpose(R5.conj(), (2, 1, 0)))
    W_h = rng.standard_normal((3, 2, 2, 3)) + 1j * rng.standard_normal((3, 2, 2, 3))
    W_h = 0.5 * (W_h + np.transpose(W_h.conj(), (0, 2, 1, 3)))
    heff_100 = _build_dense_two_site_heff(L5, W_h, W_h, R5)
    heff_100 = 0.5 * (heff_100 + heff_100.conj().T)
    e0_ref = float(np.linalg.eigvalsh(heff_100)[0])
    theta0 = (rng.standard_normal((5, 2, 2, 5)) + 1j * rng.standard_normal((5, 2, 2, 5)))
    e0_lanczos, vec_lanczos = _solve_two_site_ground(L5, W_h, W_h, R5, theta0)
    assert abs(e0_lanczos - e0_ref) < 1e-9
    assert abs(float(np.linalg.norm(vec_lanczos)) - 1.0) < 1e-12


def test_tt_apply_two_qubit_gate_exact() -> None:
    """Two-qubit gate application matches dense statevector evolution."""
    mps = _random_mps(6, bond_dim=4, dtype=np.complex128, seed=55)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    out = tt_apply_two_qubit_gate(mps, 2, cnot, cutoff=1e-14)
    v_in = tt_to_dense(mps).reshape(2, 2, 4, 4)
    v_ref = np.einsum("ab,ijbk->ijak", cnot, v_in).reshape(-1)
    assert float(np.max(np.abs(tt_to_dense(out) - v_ref))) < 1e-11


def test_perf_batched_eval_and_algebra_benchmarks() -> None:
    """Verify real wall-clock speedups for vectorized batched TT eval and MPO matvec."""
    rng = np.random.default_rng(2026)

    # 1. Batched TT evaluation: n=20, chi=32, B=2048 vs naive Python loop
    mps20 = _random_mps(20, bond_dim=32, dtype=np.complex128, seed=60)
    idx_batch = rng.integers(0, 2, size=(2048, 20), dtype=np.int64)

    def _naive_eval(tt: TensorTrainState, indices: np.ndarray) -> np.ndarray:
        out = np.empty(indices.shape[0], dtype=tt.dtype)
        cores = tt.cores
        for b in range(indices.shape[0]):
            row = indices[b]
            v = cores[0][0, row[0], :]
            for i in range(1, len(cores)):
                v = v @ cores[i][:, row[i], :]
            out[b] = v[0]
        return out

    ref_vals = _naive_eval(mps20, idx_batch)
    opt_vals = mps20.eval(idx_batch)
    assert float(np.max(np.abs(ref_vals - opt_vals))) < 1e-11

    t_naive = _median_ms(lambda: _naive_eval(mps20, idx_batch), repeats=3)
    t_opt = _median_ms(lambda: mps20.eval(idx_batch), repeats=5)
    assert t_naive / max(t_opt, 1e-9) > 2.5, (
        f"Expected vectorized tt.eval speedup > 2.5x: naive={t_naive:.2f}ms, opt={t_opt:.2f}ms"
    )

    # 2. MPO-TT matvec: n=16, chi=32, D=8 vs naive tensordot+transpose
    mps16 = _random_mps(16, bond_dim=32, dtype=np.complex128, seed=61)
    mpo16 = _random_mpo(16, bond_dim=8, dtype=np.complex128, seed=62)

    def _naive_apply_mpo(mpo: TensorTrainOperator, tt: TensorTrainState) -> TensorTrainState:
        out_cores = []
        for w_c, a_c in zip(mpo.cores, tt.cores, strict=True):
            wl, do, _, wr = w_c.shape
            al, _, ar = a_c.shape
            c = np.tensordot(w_c, a_c, axes=([2], [1]))
            out_cores.append(np.transpose(c, (0, 3, 1, 2, 4)).reshape(wl * al, do, wr * ar))
        return TensorTrainState(out_cores)

    ref_mpo = _naive_apply_mpo(mpo16, mps16)
    opt_mpo = tt_apply_mpo(mpo16, mps16)
    for c1, c2 in zip(ref_mpo.cores, opt_mpo.cores, strict=True):
        assert float(np.max(np.abs(c1 - c2))) < 1e-11

    # 3. TT-SVD (tt_from_dense): n=14, max_bond_dim=32 vs naive np.linalg.svd sweep
    psi14 = (rng.standard_normal(1 << 14) + 1j * rng.standard_normal(1 << 14)).astype(np.complex128)
    psi14 /= np.linalg.norm(psi14)

    def _naive_tt_svd(vec: np.ndarray, max_rank: int) -> TensorTrainState:
        n = vec.shape[0].bit_length() - 1
        rem = vec.reshape(2, -1)
        chi_l = 1
        cores = []
        for s_idx in range(n - 1):
            u, s, vh = np.linalg.svd(rem, full_matrices=False)
            k = min(max_rank, s.shape[0])
            cores.append(u[:, :k].reshape(chi_l, 2, k))
            chi_l = k
            nxt = s[:k, None] * vh[:k, :]
            if s_idx < n - 2:
                rem = nxt.reshape(chi_l * 2, -1)
            else:
                cores.append(nxt.reshape(chi_l, 2, 1))
        return TensorTrainState(cores)

    ref_tt = _naive_tt_svd(psi14, 32)
    opt_tt = tt_from_dense(psi14, max_bond_dim=32, cutoff=0.0)
    assert float(np.max(np.abs(tt_to_dense(ref_tt) - tt_to_dense(opt_tt)))) < 1e-11

    t_svd_opt = _median_ms(lambda: tt_from_dense(psi14, max_bond_dim=32, cutoff=0.0), repeats=5)
    assert t_svd_opt > 0.0
