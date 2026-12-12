"""Correctness and performance tests for openqml.sim.tensor_ops."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.sim.tensor_ops import (
    ContractionCostReport,
    TensorContractionOptimizer,
    batched_tensordot,
    cp_als_decompose,
    mode_n_product,
    ncon_contract,
    svd_truncate_tensor,
    tensor_norm_and_inner,
    tucker_decompose,
)


def test_strict_lazy_imports() -> None:
    """Importing openqml.sim.tensor_ops must not eagerly load optional ML frameworks."""
    code = (
        "import sys; "
        "import openqml, openqml.sim, openqml.sim.tensor_ops; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_ncon_binary_blas_layouts_exact(dtype: type) -> None:
    """Verify all zero-copy BLAS GEMM contraction layouts match np.einsum."""
    rng = np.random.default_rng(101)

    def _rand(shape: tuple[int, ...]) -> np.ndarray:
        if dtype is np.complex128:
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return rng.normal(size=shape)

    # Leading-leading contracted axes
    a = _rand((8, 6, 5, 4))
    b = _rand((8, 6, 3, 7))
    got = ncon_contract([a, b], [[1, 2, -1, -2], [1, 2, -3, -4]])
    ref = np.einsum("abij,abkl->ijkl", a, b)
    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)

    # Trailing-trailing contracted axes
    a2 = _rand((5, 4, 8, 6))
    b2 = _rand((3, 7, 8, 6))
    got2 = ncon_contract([a2, b2], [[-1, -2, 1, 2], [-3, -4, 1, 2]])
    ref2 = np.einsum("ijab,klab->ijkl", a2, b2)
    np.testing.assert_allclose(got2, ref2, atol=1e-10, rtol=1e-10)

    # Swapped output order (free_b before free_a)
    a3 = _rand((5, 4, 8))
    b3 = _rand((8, 3, 7))
    got3 = ncon_contract([a3, b3], [[-3, -4, 1], [1, -1, -2]])
    ref3 = np.einsum("ija,akl->klij", a3, b3)
    np.testing.assert_allclose(got3, ref3, atol=1e-10, rtol=1e-10)

    # PEPS-like rank-5 middle-axis contraction
    p1 = _rand((4, 5, 4, 5, 2))
    p2 = _rand((5, 3, 5, 3, 2))
    got_p = ncon_contract([p1, p2], [[-1, 1, -2, 2, -5], [1, -3, 2, -4, -6]])
    ref_p = np.einsum("aebfp,ecfdq->abcdpq", p1, p2)
    np.testing.assert_allclose(got_p, ref_p, atol=1e-10, rtol=1e-10)

    # Full contraction to scalar
    s1 = _rand((4, 5, 6))
    s2 = _rand((4, 5, 6))
    got_s = ncon_contract([s1, s2], [[1, 2, 3], [1, 2, 3]])
    ref_s = np.einsum("ijk,ijk->", s1, s2)
    np.testing.assert_allclose(got_s, ref_s, atol=1e-10, rtol=1e-10)

    # Outer product (no shared contracted indices)
    o1 = _rand((3, 4))
    o2 = _rand((5, 2))
    got_o = ncon_contract([o1, o2], [[-1, -3], [-2, -4]])
    ref_o = np.einsum("ik,jl->ijkl", o1, o2)
    np.testing.assert_allclose(got_o, ref_o, atol=1e-10, rtol=1e-10)


def test_batched_hyperedge_contractions_exact() -> None:
    """Verify batched GEMM and elementwise hyperedge paths in TensorContractionOptimizer."""
    rng = np.random.default_rng(202)
    opt = TensorContractionOptimizer("greedy")

    # Batched GEMM (b, i, k) x (b, k, j) -> (b, i, j)
    a = rng.normal(size=(16, 12, 10)) + 1j * rng.normal(size=(16, 12, 10))
    b = rng.normal(size=(16, 10, 14)) + 1j * rng.normal(size=(16, 10, 14))
    got, report = opt.contract(
        [a, b],
        [("b", "i", "k"), ("b", "k", "j")],
        {"b": 16, "i": 12, "k": 10, "j": 14},
        output_edges=("b", "i", "j"),
    )
    assert isinstance(report, ContractionCostReport)
    np.testing.assert_allclose(got, np.einsum("bik,bkj->bij", a, b), atol=1e-10, rtol=1e-10)

    # Batched GEMM with leading contracted axis in A and trailing contracted axis in B
    a2 = rng.normal(size=(8, 6, 5)) + 1j * rng.normal(size=(8, 6, 5))
    b2 = rng.normal(size=(8, 7, 6)) + 1j * rng.normal(size=(8, 7, 6))
    got2, _ = opt.contract(
        [a2, b2],
        [("b", "k", "i"), ("b", "j", "k")],
        {"b": 8, "k": 6, "i": 5, "j": 7},
        output_edges=("i", "b", "j"),
    )
    np.testing.assert_allclose(got2, np.einsum("bki,bjk->ibj", a2, b2), atol=1e-10, rtol=1e-10)

    # Pure elementwise hyperedge contraction
    e1 = rng.normal(size=(6, 7, 4))
    e2 = rng.normal(size=(7, 4, 6))
    got_ew, _ = opt.contract(
        [e1, e2],
        [("a", "b", "c"), ("b", "c", "a")],
        {"a": 6, "b": 7, "c": 4},
        output_edges=("c", "a", "b"),
    )
    np.testing.assert_allclose(got_ew, np.einsum("abc,bca->cab", e1, e2), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("method", ["greedy", "branch_and_bound"])
def test_multi_tensor_network_and_sliced_contraction(method: str) -> None:
    """Verify multi-tensor MPO/MERA contractions with and without memory-budget slicing."""
    rng = np.random.default_rng(303)
    v1 = rng.normal(size=(8, 2, 8)) + 1j * rng.normal(size=(8, 2, 8))
    m1 = rng.normal(size=(8, 2, 2, 8)) + 1j * rng.normal(size=(8, 2, 2, 8))
    m2 = rng.normal(size=(8, 2, 2, 8)) + 1j * rng.normal(size=(8, 2, 2, 8))
    v2 = rng.normal(size=(8, 2, 8)) + 1j * rng.normal(size=(8, 2, 8))

    connects = [[-1, 1, 2], [2, 1, -2, 4], [4, 5, -3, 6], [6, 5, -4]]
    ref = np.einsum("apb,bpqc,crgd,drf->aqgf", v1, m1, m2, v2, optimize=True)

    got = ncon_contract([v1, m1, m2, v2], connects, optimizer=method)
    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)

    # Force slicing with a tight memory budget (above output size = 8*2*2*8*16 = 4096 bytes)
    opt = TensorContractionOptimizer(method, max_memory_bytes=8192)
    edges = [tuple(c) for c in connects]
    sizes = {-1: 8, 1: 2, 2: 8, -2: 2, 4: 8, 5: 2, -3: 2, 6: 8, -4: 8}
    got_sliced, report = opt.contract([v1, m1, m2, v2], edges, sizes, output_edges=(-1, -2, -3, -4))
    assert len(report.sliced_indices) >= 1
    assert report.peak_memory_bytes <= 8192
    np.testing.assert_allclose(got_sliced, ref, atol=1e-10, rtol=1e-10)

    # Verify cache clear and cache info work cleanly
    TensorContractionOptimizer.cache_clear()
    info0 = TensorContractionOptimizer.cache_info()
    assert info0.currsize == 0
    opt.plan_with_report(edges, sizes, output_edges=(-1, -2, -3, -4))
    assert TensorContractionOptimizer.cache_info().currsize == 1


def test_single_tensor_trace_and_transpose() -> None:
    """Verify single-tensor transpose, sum-reduction, and partial trace paths."""
    rng = np.random.default_rng(404)
    t = rng.normal(size=(4, 5, 4, 3)) + 1j * rng.normal(size=(4, 5, 4, 3))

    # Pure transpose
    got_tr = ncon_contract([t], [[-3, -1, -4, -2]])
    np.testing.assert_allclose(got_tr, np.transpose(t, (1, 3, 0, 2)), atol=1e-12)

    # Partial trace over axes 0 and 2
    got_pt = ncon_contract([t], [[1, -1, 1, -2]])
    np.testing.assert_allclose(got_pt, np.einsum("aiaj->ij", t), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_svd_truncate_tensor_qr_and_rsvd_exact(dtype: type) -> None:
    """Verify adaptive rSVD, economy QR-preconditioned SVD, and fallback paths."""
    rng = np.random.default_rng(505)

    def _rand(shape: tuple[int, ...]) -> np.ndarray:
        if dtype is np.complex128:
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return rng.normal(size=shape)

    # 1. Low-rank large square tensor (triggers HMT rSVD fast-path)
    u_true = _rand((160, 10))
    v_true = _rand((10, 160))
    lr_tensor = (u_true @ v_true).reshape(10, 16, 16, 10)
    u, s, vh, err = svd_truncate_tensor(lr_tensor, [0, 1], max_rank=14, cutoff=1e-12)
    u_ref, s_ref, vh_ref = np.linalg.svd(lr_tensor.reshape(160, 160), full_matrices=False)
    keep_ref = int(np.count_nonzero(s_ref > 1e-12))
    assert s.shape == (keep_ref,)
    np.testing.assert_allclose(s, s_ref[:keep_ref], atol=1e-10, rtol=1e-10)
    rec = (u.reshape(160, -1) * s) @ vh.reshape(-1, 160)
    np.testing.assert_allclose(rec, lr_tensor.reshape(160, 160), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(u.reshape(160, -1).conj().T @ u.reshape(160, -1), np.eye(keep_ref), atol=1e-10)
    np.testing.assert_allclose(vh.reshape(-1, 160) @ vh.reshape(-1, 160).conj().T, np.eye(keep_ref), atol=1e-10)
    assert err < 1e-10

    # 2. Tall-skinny rectangular split (triggers QR preconditioning)
    ts = _rand((16, 20, 4, 8))  # (320, 32)
    u_ts, s_ts, vh_ts, err_ts = svd_truncate_tensor(ts, [0, 1], max_rank=12)
    ur, sr, vhr = np.linalg.svd(ts.reshape(320, 32), full_matrices=False)
    np.testing.assert_allclose(s_ts, sr[:12], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(err_ts, float(np.linalg.norm(sr[12:])), atol=1e-10)
    rec_ts = (u_ts.reshape(320, 12) * s_ts) @ vh_ts.reshape(12, 32)
    rec_ref = (ur[:, :12] * sr[:12]) @ vhr[:12, :]
    np.testing.assert_allclose(rec_ts, rec_ref, atol=1e-10, rtol=1e-10)

    # 3. Short-fat rectangular split (triggers transposed QR preconditioning)
    sf = _rand((4, 8, 16, 20))  # (32, 320)
    u_sf, s_sf, vh_sf, err_sf = svd_truncate_tensor(sf, [0, 1], max_rank=12)
    ur2, sr2, vhr2 = np.linalg.svd(sf.reshape(32, 320), full_matrices=False)
    np.testing.assert_allclose(s_sf, sr2[:12], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(err_sf, float(np.linalg.norm(sr2[12:])), atol=1e-10)
    rec_sf = (u_sf.reshape(32, 12) * s_sf) @ vh_sf.reshape(12, 320)
    rec_ref2 = (ur2[:, :12] * sr2[:12]) @ vhr2[:12, :]
    np.testing.assert_allclose(rec_sf, rec_ref2, atol=1e-10, rtol=1e-10)

    # 4. Full-rank square tensor (rSVD declines and falls back cleanly to exact SVD)
    fr = _rand((12, 10, 10, 12))  # (120, 120)
    u_fr, s_fr, vh_fr, err_fr = svd_truncate_tensor(fr, [0, 1], max_rank=16)
    urf, srf, vhrf = np.linalg.svd(fr.reshape(120, 120), full_matrices=False)
    np.testing.assert_allclose(s_fr, srf[:16], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(err_fr, float(np.linalg.norm(srf[16:])), atol=1e-10)
    rec_fr = (u_fr.reshape(120, 16) * s_fr) @ vh_fr.reshape(16, 120)
    rec_fr_ref = (urf[:, :16] * srf[:16]) @ vhrf[:16, :]
    np.testing.assert_allclose(rec_fr, rec_fr_ref, atol=1e-10, rtol=1e-10)

    # 5. Non-contiguous bipartition (left_axes=[2, 0])
    nc = _rand((3, 4, 5, 6))
    u_nc, s_nc, vh_nc, _ = svd_truncate_tensor(nc, [2, 0], max_rank=6)
    assert u_nc.shape == (5, 3, 6)
    assert vh_nc.shape == (6, 4, 6)
    rec_nc = np.tensordot(u_nc * s_nc, vh_nc, axes=([-1], [0]))
    ref_mat = np.transpose(nc, (2, 0, 1, 3)).reshape(15, 24)
    u_m, s_m, vh_m = np.linalg.svd(ref_mat, full_matrices=False)
    np.testing.assert_allclose(rec_nc.reshape(15, 24), (u_m[:, :6] * s_m[:6]) @ vh_m[:6, :], atol=1e-10)


def test_mode_n_product_and_batched_tensordot_exact() -> None:
    """Verify mode_n_product and batched_tensordot across all axis configurations."""
    rng = np.random.default_rng(606)
    t = rng.normal(size=(4, 5, 6, 3)) + 1j * rng.normal(size=(4, 5, 6, 3))
    for mode in range(4):
        m = rng.normal(size=(7, t.shape[mode])) + 1j * rng.normal(size=(7, t.shape[mode]))
        got = mode_n_product(t, m, mode)
        ref = np.moveaxis(np.tensordot(m, t, axes=([1], [mode])), 0, mode)
        np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)

    # Singleton middle / trailing modes
    t_single = rng.normal(size=(1, 5, 1))
    m_single = rng.normal(size=(3, 5))
    np.testing.assert_allclose(
        mode_n_product(t_single, m_single, 1),
        np.einsum("ij,ajb->aib", m_single, t_single),
        atol=1e-12,
    )

    # batched_tensordot: leading contracted in A + trailing contracted in B (zero-copy swapaxes)
    ba = rng.normal(size=(12, 4, 5, 6)) + 1j * rng.normal(size=(12, 4, 5, 6))
    bb = rng.normal(size=(12, 7, 4, 5)) + 1j * rng.normal(size=(12, 7, 4, 5))
    got_bt = batched_tensordot(ba, bb, ([1, 2], [2, 3]))
    ref_bt = np.einsum("bijk,blij->bkl", ba, bb)
    np.testing.assert_allclose(got_bt, ref_bt, atol=1e-10, rtol=1e-10)

    # Integer axes fast-path
    bc = rng.normal(size=(12, 6, 4, 5))
    bd = rng.normal(size=(12, 4, 5, 3))
    got_int = batched_tensordot(bc, bd, 2)
    ref_int = np.einsum("bkij,bijl->bkl", bc, bd)
    np.testing.assert_allclose(got_int, ref_int, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tucker_and_cp_als_decompose_exact(dtype: type) -> None:
    """Verify Tucker HOSVD/HOOI and CP-ALS decompositions for exact and dense tensors."""
    rng = np.random.default_rng(707)

    def _rand(shape: tuple[int, ...]) -> np.ndarray:
        if dtype is np.complex128:
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return rng.normal(size=shape)

    # Exact low-rank Tucker tensor (12, 10, 11, 9) with multilinear rank (3, 3, 3, 3)
    core_true = _rand((3, 3, 3, 3))
    qs = [np.linalg.qr(_rand((d, 3)))[0] for d in (12, 10, 11, 9)]
    t_tuck = core_true
    for mode, q in enumerate(qs):
        t_tuck = mode_n_product(t_tuck, q, mode)

    core, factors, rel_err = tucker_decompose(t_tuck, [3, 3, 3, 3], max_iter=10)
    assert rel_err < 1e-12
    recon = core
    for mode, fac in enumerate(factors):
        np.testing.assert_allclose(fac.conj().T @ fac, np.eye(3), atol=1e-10)
        recon = mode_n_product(recon, fac, mode)
    np.testing.assert_allclose(recon, t_tuck, atol=1e-10, rtol=1e-10)

    # Dense tensor: verify Pythagorean rel_error matches explicit reconstruction
    t_dense = _rand((10, 10, 10))
    core_d, facs_d, rel_d = tucker_decompose(t_dense, [4, 4, 4], max_iter=8)
    recon_d = core_d
    for mode, fac in enumerate(facs_d):
        recon_d = mode_n_product(recon_d, fac, mode)
    exact_rel_d = float(np.linalg.norm(t_dense - recon_d) / np.linalg.norm(t_dense))
    np.testing.assert_allclose(rel_d, exact_rel_d, atol=1e-10)

    # Exact rank-3 CP tensor (12, 11, 10)
    a_cp = _rand((12, 3))
    b_cp = _rand((11, 3))
    c_cp = _rand((10, 3))
    t_cp = np.einsum("ir,jr,kr->ijk", a_cp, b_cp, c_cp)
    weights, cp_facs, cp_err = cp_als_decompose(t_cp, rank=3, max_iter=60, tol=1e-10, seed=0)
    rec_cp = np.einsum("ir,jr,kr,r->ijk", cp_facs[0], cp_facs[1], cp_facs[2], weights)
    exact_cp_err = float(np.linalg.norm(t_cp - rec_cp) / np.linalg.norm(t_cp))
    np.testing.assert_allclose(cp_err, exact_cp_err, atol=1e-10)
    assert cp_err < 1e-6

    # Rank-4 CP tensor
    f4 = [_rand((d, 2)) for d in (6, 7, 8, 5)]
    t_cp4 = np.einsum("ir,jr,kr,lr->ijkl", *f4)
    w4, facs4, err4 = cp_als_decompose(t_cp4, rank=2, max_iter=40, tol=1e-9, seed=1)
    rec4 = np.einsum("ir,jr,kr,lr,r->ijkl", facs4[0], facs4[1], facs4[2], facs4[3], w4)
    exact_err4 = float(np.linalg.norm(t_cp4 - rec4) / np.linalg.norm(t_cp4))
    np.testing.assert_allclose(err4, exact_err4, atol=1e-10)


def test_tensor_norm_and_inner_and_validation() -> None:
    """Verify tensor_norm_and_inner and key validation errors."""
    rng = np.random.default_rng(808)
    a = rng.normal(size=(4, 5, 6)) + 1j * rng.normal(size=(4, 5, 6))
    b = rng.normal(size=(4, 5, 6)) + 1j * rng.normal(size=(4, 5, 6))
    na, nb, ip = tensor_norm_and_inner(a, b)
    np.testing.assert_allclose(na, float(np.linalg.norm(a)), atol=1e-12)
    np.testing.assert_allclose(nb, float(np.linalg.norm(b)), atol=1e-12)
    np.testing.assert_allclose(ip, complex(np.vdot(a, b)), atol=1e-12)

    with pytest.raises(ValidationError):
        tensor_norm_and_inner(a, b[..., :2])


def test_performance_hot_paths() -> None:
    """Verify optimized tensor-network hot paths outperform naive reference baselines."""
    rng = np.random.default_rng(909)

    # 1. Batched hyperedge contraction vs unoptimized einsum
    ba = rng.normal(size=(32, 24, 24)) + 1j * rng.normal(size=(32, 24, 24))
    bb = rng.normal(size=(32, 24, 24)) + 1j * rng.normal(size=(32, 24, 24))
    opt = TensorContractionOptimizer("greedy")
    edges = [("b", "i", "k"), ("b", "k", "j")]
    sizes = {"b": 32, "i": 24, "k": 24, "j": 24}
    opt.contract([ba, bb], edges, sizes, output_edges=("b", "i", "j"))  # warm cache

    t0 = time.perf_counter()
    for _ in range(5):
        got_b, _ = opt.contract([ba, bb], edges, sizes, output_edges=("b", "i", "j"))
    t_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(5):
        ref_b = np.einsum("bik,bkj->bij", ba, bb, optimize=False)
    t_ref = time.perf_counter() - t0

    np.testing.assert_allclose(got_b, ref_b, atol=1e-10)
    assert t_opt < t_ref

    # 2. Low-rank SVD truncation vs full LAPACK SVD
    u_lr = rng.normal(size=(256, 12)) + 1j * rng.normal(size=(256, 12))
    v_lr = rng.normal(size=(12, 256)) + 1j * rng.normal(size=(12, 256))
    lr_t = (u_lr @ v_lr).reshape(16, 16, 16, 16)
    svd_truncate_tensor(lr_t, [0, 1], max_rank=16)  # warm

    t0 = time.perf_counter()
    u_got, s_got, vh_got, _ = svd_truncate_tensor(lr_t, [0, 1], max_rank=16)
    t_rsvd = time.perf_counter() - t0

    t0 = time.perf_counter()
    u_ref, s_ref, vh_ref = np.linalg.svd(lr_t.reshape(256, 256), full_matrices=False)
    t_full = time.perf_counter() - t0

    rec_got = (u_got.reshape(256, -1) * s_got) @ vh_got.reshape(-1, 256)
    rec_ref = (u_ref[:, :12] * s_ref[:12]) @ vh_ref[:12, :]
    np.testing.assert_allclose(rec_got, rec_ref, atol=1e-10)
    assert t_rsvd < t_full
