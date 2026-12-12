"""Correctness, edge-case, and performance tests for Successive Randomized Compression (SRC)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.sim.tensor_train import (
    TensorTrainOperator,
    TensorTrainState,
    _apply_two_site_heff,
    _dmrg_left_env,
    _dmrg_right_env,
    mpo_mps_src_contract,
    tt_add,
    tt_apply_mpo,
    tt_canonicalize,
    tt_compress,
    tt_dmrg_ground_state,
    tt_inner,
)


def _random_mps(
    n_sites: int,
    bond_dim: int,
    *,
    dtype: np.dtype = np.complex128,
    seed: int = 0,
    decay: float | None = None,
) -> TensorTrainState:
    rng = np.random.default_rng(seed)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    cores: list[np.ndarray] = []
    for i in range(n_sites):
        chi_l = 1 if i == 0 else min(bond_dim, 2 ** min(i, n_sites - i))
        chi_r = 1 if i == n_sites - 1 else min(bond_dim, 2 ** min(i + 1, n_sites - i - 1))
        if is_complex:
            arr = (
                rng.standard_normal((chi_l, 2, chi_r)) + 1j * rng.standard_normal((chi_l, 2, chi_r))
            ).astype(dtype)
        else:
            arr = rng.standard_normal((chi_l, 2, chi_r)).astype(dtype)
        if decay is not None and chi_r > 1:
            weights = decay ** np.arange(chi_r, dtype=np.float64)
            arr = arr * weights[None, None, :]
        arr = arr / max(float(np.linalg.norm(arr)), 1e-15)
        cores.append(arr)
    return TensorTrainState(cores)


def _random_mpo(
    n_sites: int,
    bond_dim: int,
    *,
    dtype: np.dtype = np.complex128,
    seed: int = 1,
    decay: float | None = None,
) -> TensorTrainOperator:
    rng = np.random.default_rng(seed)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    cores: list[np.ndarray] = []
    for i in range(n_sites):
        d_l = 1 if i == 0 else bond_dim
        d_r = 1 if i == n_sites - 1 else bond_dim
        if is_complex:
            arr = (
                rng.standard_normal((d_l, 2, 2, d_r)) + 1j * rng.standard_normal((d_l, 2, 2, d_r))
            ).astype(dtype)
        else:
            arr = rng.standard_normal((d_l, 2, 2, d_r)).astype(dtype)
        if decay is not None and d_r > 1:
            weights = decay ** np.arange(d_r, dtype=np.float64)
            arr = arr * weights[None, None, None, :]
        arr = arr / max(float(np.linalg.norm(arr)), 1e-15)
        cores.append(arr)
    return TensorTrainOperator(cores)


def _relative_tt_error(ref: TensorTrainState, approx: TensorTrainState) -> float:
    """Compute ||ref - approx||_F / ||ref||_F directly in TT format (O(n chi^3))."""
    ref_norm_sq = float(tt_inner(ref, ref).real)
    approx_norm_sq = float(tt_inner(approx, approx).real)
    overlap = tt_inner(ref, approx)
    diff_sq = max(0.0, ref_norm_sq + approx_norm_sq - 2.0 * float(overlap.real))
    return float(np.sqrt(diff_sq) / max(np.sqrt(max(ref_norm_sq, 0.0)), 1e-30))


@pytest.mark.parametrize("n_sites", [4, 6, 8, 10])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_src_exact_recovery_when_rank_within_sketch(n_sites: int, dtype: np.dtype) -> None:
    """SRC recovers exact MPO-MPS product to < 1e-11 when exact rank <= chi_bar'."""
    mps = _random_mps(n_sites, bond_dim=3, dtype=dtype, seed=100 + n_sites)
    mpo = _random_mpo(n_sites, bond_dim=3, dtype=dtype, seed=200 + n_sites)
    # Exact product bond dim is at most 3 * 3 = 9.
    exact = tt_apply_mpo(mpo, mps)
    approx = mpo_mps_src_contract(mpo, mps, max_bond_dim=9, oversampling=6, seed=42)

    assert approx.dtype == np.dtype(dtype)
    assert approx.max_bond_dim <= 9

    # Dense check for n <= 10 (2^10 = 1024)
    v_exact = exact.to_dense()
    v_approx = approx.to_dense()
    rel_err = float(np.linalg.norm(v_exact - v_approx) / np.linalg.norm(v_exact))
    fidelity = abs(np.vdot(v_exact, v_approx)) / (
        float(np.linalg.norm(v_exact)) * float(np.linalg.norm(v_approx))
    )

    assert rel_err < 1e-11
    assert abs(1.0 - fidelity) < 1e-11


def test_src_apply_method_matches_function() -> None:
    """TensorTrainOperator.apply_src delegates identically to mpo_mps_src_contract."""
    mps = _random_mps(6, bond_dim=4, dtype=np.complex128, seed=7)
    mpo = _random_mpo(6, bond_dim=3, dtype=np.complex128, seed=8)
    out_fn = mpo_mps_src_contract(mpo, mps, max_bond_dim=12, seed=123)
    out_meth = mpo.apply_src(mps, max_bond_dim=12, seed=123)

    for c1, c2 in zip(out_fn.cores, out_meth.cores, strict=True):
        np.testing.assert_array_equal(c1, c2)


def test_src_deterministic_seeding() -> None:
    """Identical seeds produce bitwise identical MPS cores."""
    mps = _random_mps(8, bond_dim=6, dtype=np.complex128, seed=11)
    mpo = _random_mpo(8, bond_dim=4, dtype=np.complex128, seed=12)

    r1 = mpo_mps_src_contract(mpo, mps, max_bond_dim=8, seed=2026)
    r2 = mpo_mps_src_contract(mpo, mps, max_bond_dim=8, seed=2026)
    for c1, c2 in zip(r1.cores, r2.cores, strict=True):
        np.testing.assert_array_equal(c1, c2)


def test_src_final_round_toggle() -> None:
    """final_round=False skips final SVD and preserves oversampled rank chi_bar'."""
    mps = _random_mps(8, bond_dim=6, dtype=np.float64, seed=21)
    mpo = _random_mpo(8, bond_dim=4, dtype=np.float64, seed=22)

    unrounded = mpo_mps_src_contract(
        mpo, mps, max_bond_dim=4, oversampling=6, final_round=False, seed=9
    )
    rounded = mpo_mps_src_contract(
        mpo, mps, max_bond_dim=4, oversampling=6, final_round=True, seed=9
    )
    assert unrounded.max_bond_dim <= 10
    assert rounded.max_bond_dim <= 4
    assert unrounded.truncation_error == 0.0
    assert rounded.truncation_error >= 0.0


@pytest.mark.parametrize("n_sites", [1, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_src_small_site_edge_cases(n_sites: int, dtype: np.dtype) -> None:
    """1-site and 2-site MPS/MPO edge cases recover exact products."""
    mps = _random_mps(n_sites, bond_dim=2, dtype=dtype, seed=31 + n_sites)
    mpo = _random_mpo(n_sites, bond_dim=2, dtype=dtype, seed=41 + n_sites)

    exact = tt_apply_mpo(mpo, mps).to_dense()
    approx = mpo_mps_src_contract(mpo, mps, max_bond_dim=4, seed=5).to_dense()
    rel_err = float(np.linalg.norm(exact - approx) / np.linalg.norm(exact))
    assert rel_err < 1e-12


def test_src_zero_norm_mps() -> None:
    """Zero-norm MPS produces finite zero-norm output without NaNs."""
    zeros = TensorTrainState(
        [
            np.zeros((1, 2, 2), dtype=np.complex128),
            np.zeros((2, 2, 2), dtype=np.complex128),
            np.zeros((2, 2, 2), dtype=np.complex128),
            np.zeros((2, 2, 1), dtype=np.complex128),
        ]
    )
    mpo = _random_mpo(4, bond_dim=3, dtype=np.complex128, seed=55)
    out = mpo_mps_src_contract(mpo, zeros, max_bond_dim=4, seed=0)
    assert out.norm() == 0.0
    assert all(np.all(np.isfinite(c)) for c in out.cores)


def test_src_validation_errors() -> None:
    """Invalid arguments raise ValidationError cleanly."""
    mps4 = _random_mps(4, bond_dim=2, seed=1)
    mpo4 = _random_mpo(4, bond_dim=2, seed=2)
    mpo5 = _random_mpo(5, bond_dim=2, seed=3)

    with pytest.raises(ValidationError):
        mpo_mps_src_contract("not_mpo", mps4, max_bond_dim=4)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, "not_mps", max_bond_dim=4)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo5, mps4, max_bond_dim=4)
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, mps4, max_bond_dim=0)
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, mps4, max_bond_dim=4, oversampling=-1)
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, mps4, max_bond_dim=4, final_round="yes")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, mps4, max_bond_dim=4, cutoff=-1e-5)
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo4, mps4, max_bond_dim=4, seed=-1)

    # Physical dimension mismatch
    mpo_d3 = TensorTrainOperator(
        [np.ones((1, 3, 3, 1), dtype=np.float64) for _ in range(4)]
    )
    with pytest.raises(ValidationError):
        mpo_mps_src_contract(mpo_d3, mps4, max_bond_dim=4)


def test_src_high_bond_dim_accuracy_and_speedup_benchmark() -> None:
    """Benchmark SRC vs exact apply+compress at n=12, chi=16, D=8, target chi_bar=16."""
    n_sites = 12
    chi_in = 16
    mpo_d = 8
    target_chi = 16

    # Decaying-spectrum MPS & MPO (representative of physical/entanglement-bounded states)
    mps = _random_mps(n_sites, bond_dim=chi_in, dtype=np.complex128, seed=701, decay=0.65)
    mpo = _random_mpo(n_sites, bond_dim=mpo_d, dtype=np.complex128, seed=702, decay=0.65)

    # Warm-up BLAS / LAPACK kernels
    _ = mpo_mps_src_contract(mpo, mps, max_bond_dim=target_chi, seed=0)

    t0 = time.perf_counter()
    exact_compressed = tt_apply_mpo(mpo, mps, max_bond_dim=target_chi)
    t_exact = time.perf_counter() - t0

    t1 = time.perf_counter()
    src_compressed = mpo_mps_src_contract(mpo, mps, max_bond_dim=target_chi, seed=42)
    t_src = time.perf_counter() - t1

    speedup = t_exact / max(t_src, 1e-12)
    rel_diff = _relative_tt_error(exact_compressed, src_compressed)

    assert src_compressed.max_bond_dim <= target_chi
    assert rel_diff < 1e-2, f"Expected low relative error vs exact TT-SVD, got {rel_diff:.3e}"
    assert speedup > 2.0, (
        f"Expected significant SRC speedup at n={n_sites}, chi={chi_in}, D={mpo_d}: "
        f"exact={t_exact:.4f}s, src={t_src:.4f}s, speedup={speedup:.2f}x"
    )


def test_dmrg_blas_contractions_match_einsum() -> None:
    """Verify BLAS-optimized DMRG environment & H_eff contractions match einsum exactly."""
    rng = np.random.default_rng(99)
    chi_l, chi_r, d, w_l, w_m, w_r = 6, 8, 2, 4, 5, 4
    L = rng.standard_normal((chi_l, w_l, chi_l)) + 1j * rng.standard_normal((chi_l, w_l, chi_l))
    A = rng.standard_normal((chi_l, d, chi_r)) + 1j * rng.standard_normal((chi_l, d, chi_r))
    W1 = rng.standard_normal((w_l, d, d, w_m)) + 1j * rng.standard_normal((w_l, d, d, w_m))
    W2 = rng.standard_normal((w_m, d, d, w_r)) + 1j * rng.standard_normal((w_m, d, d, w_r))
    R = rng.standard_normal((chi_r, w_r, chi_r)) + 1j * rng.standard_normal((chi_r, w_r, chi_r))
    theta = rng.standard_normal((chi_l, d, d, chi_r)) + 1j * rng.standard_normal(
        (chi_l, d, d, chi_r)
    )

    # Left env reference
    t1 = np.einsum("lwk,lpb->wkpb", L, np.conj(A), optimize=True)
    t2 = np.einsum("wkpb,wpqr->kqrb", t1, W1, optimize=True)
    ref_L = np.einsum("kqrb,kqc->brc", t2, A, optimize=True)
    np.testing.assert_allclose(_dmrg_left_env(L, A, W1), ref_L, atol=1e-12, rtol=1e-12)

    # Right env reference
    B = rng.standard_normal((chi_l, d, chi_r)) + 1j * rng.standard_normal((chi_l, d, chi_r))
    r1 = np.einsum("rwk,lpr->lwpk", R, np.conj(B), optimize=True)
    r2 = np.einsum("lwpk,apqw->laqk", r1, W2, optimize=True)
    ref_R = np.einsum("laqk,mqk->lam", r2, B, optimize=True)
    np.testing.assert_allclose(_dmrg_right_env(R, B, W2), ref_R, atol=1e-12, rtol=1e-12)

    # 2-site H_eff matvec reference
    h1 = np.einsum("abk,kcde->abcde", L, theta, optimize=True)
    h2 = np.einsum("abcde,bfcg->afdeg", h1, W1, optimize=True)
    h3 = np.einsum("afdeg,ghdi->afhei", h2, W2, optimize=True)
    ref_H = np.einsum("afhei,jie->afhj", h3, R, optimize=True)
    np.testing.assert_allclose(_apply_two_site_heff(L, W1, W2, R, theta), ref_H, atol=1e-12, rtol=1e-12)
