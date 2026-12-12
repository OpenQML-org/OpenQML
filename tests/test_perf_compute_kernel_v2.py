"""Numerical equivalence, contract, and performance tests for ComputeKernel."""

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.linalg

import openqml as oq
from openqml.compute.kernel import ComputeKernel, ComputePolicy, RealOps, floating_array


def _median_seconds(fn, repeats=3):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def test_strict_lazy_imports_in_fresh_subprocess():
    code = (
        "import sys; "
        "import openqml, openqml.compute, openqml.compute.kernel; "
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


@pytest.mark.parametrize(
    "shape_a,shape_b,dtype",
    [
        ((16, 16), (16, 16), np.float64),
        ((12, 20), (20, 9), np.complex128),
        ((8, 12, 16), (8, 16, 10), np.float64),
        ((4, 1, 8, 6), (1, 3, 6, 5), np.complex128),
    ],
)
def test_matmul_exact_equivalence(shape_a, shape_b, dtype):
    rng = np.random.default_rng(101)
    a = rng.standard_normal(shape_a).astype(dtype)
    b = rng.standard_normal(shape_b).astype(dtype)
    if np.iscomplexobj(a):
        a = a + 1j * rng.standard_normal(shape_a)
        b = b + 1j * rng.standard_normal(shape_b)
    kernel = ComputeKernel()
    budgeted = ComputeKernel(ComputePolicy(max_memory_mb=64.0))
    ref = np.matmul(a, b)
    out1 = kernel.matmul(a, b)
    out2 = budgeted.matmul(a, b)
    scale = max(float(np.max(np.abs(ref))), 1.0)
    assert np.max(np.abs(out1 - ref)) / scale < 1e-13
    assert np.max(np.abs(out2 - ref)) / scale < 1e-13


def test_matmul_out_parameter_preserves_buffer():
    rng = np.random.default_rng(102)
    a = rng.standard_normal((16, 16))
    b = rng.standard_normal((16, 16))
    out = np.empty((16, 16), dtype=np.float64)
    kernel = ComputeKernel()
    res = kernel.matmul(a, b, out=out)
    assert res is out
    assert np.max(np.abs(out - (a @ b))) < 1e-13


@pytest.mark.parametrize(
    "equation,shape_a,shape_b",
    [
        ("ij,jk->ik", (16, 20), (20, 12)),
        ("ij,kj->ik", (16, 20), (12, 20)),
        ("ji,jk->ik", (20, 16), (20, 12)),
        ("ji,kj->ik", (20, 16), (12, 20)),
        ("bij,bjk->bik", (8, 10, 12), (8, 12, 7)),
        ("bij,bkj->bik", (8, 10, 12), (8, 7, 12)),
        ("...ij,...jk->...ik", (3, 4, 8, 6), (1, 4, 6, 5)),
        ("...ij,...kj->...ik", (3, 4, 8, 6), (1, 4, 5, 6)),
        ("ij,j->i", (16, 24), (24,)),
        ("i,i->", (64,), (64,)),
        ("ij,jk->ik", (64, 64), (64, 48)),
        ("bij,bjk->bik", (32, 16, 16), (32, 16, 16)),
        ("abij,abjk->abik", (4, 8, 16, 12), (4, 8, 12, 10)),
        ("ij,jk->ki", (64, 48), (48, 40)),
    ],
)
def test_einsum_exact_equivalence(equation, shape_a, shape_b):
    rng = np.random.default_rng(202)
    a = rng.standard_normal(shape_a) + 1j * rng.standard_normal(shape_a)
    b = rng.standard_normal(shape_b) + 1j * rng.standard_normal(shape_b)
    kernel = ComputeKernel()
    budgeted = ComputeKernel(ComputePolicy(max_memory_mb=64.0))
    ref = np.einsum(equation, a, b)
    res1 = kernel.einsum(equation, a, b)
    res2 = budgeted.einsum(equation, a, b)
    assert np.max(np.abs(res1 - ref)) < 1e-13
    assert np.max(np.abs(res2 - ref)) < 1e-13


def test_einsum_three_operand_and_cache_reuse():
    rng = np.random.default_rng(203)
    a = rng.standard_normal((32, 32)) / np.sqrt(32.0)
    b = rng.standard_normal((32, 32)) / np.sqrt(32.0)
    c = rng.standard_normal((32, 16)) / np.sqrt(32.0)
    kernel = ComputeKernel()
    ref = np.einsum("ij,jk,kl->il", a, b, c)
    out1 = kernel.einsum("ij,jk,kl->il", a, b, c)
    out2 = kernel.einsum("ij,jk,kl->il", a, b, c)
    assert np.max(np.abs(out1 - ref)) < 1e-13
    assert np.max(np.abs(out2 - ref)) < 1e-13
    assert kernel.cache_info()["hits"] >= 1


@pytest.mark.parametrize(
    "shape_a,shape_b,axes",
    [
        ((8, 6, 4), (4, 5), 1),
        ((6, 5, 4, 3), (4, 3, 7), 2),
        ((4, 3), (5, 2), 0),
        ((4, 6, 5), (6, 4, 7), ([1, 0], [0, 1])),
        ((5, 4, 3), (3, 4, 5), ([-1, -2], [0, 1])),
        ((6, 5), (6, 5), ([0, 1], [0, 1])),
    ],
)
def test_tensordot_exact_equivalence(shape_a, shape_b, axes):
    rng = np.random.default_rng(303)
    a = rng.standard_normal(shape_a) + 1j * rng.standard_normal(shape_a)
    b = rng.standard_normal(shape_b) + 1j * rng.standard_normal(shape_b)
    kernel = ComputeKernel()
    ref = np.tensordot(a, b, axes=axes)
    out = kernel.tensordot(a, b, axes=axes)
    assert out.shape == ref.shape
    assert np.max(np.abs(out - ref)) < 1e-13


def test_tensordot_budget_and_validation():
    kernel = ComputeKernel(ComputePolicy(max_memory_mb=0.01))
    with pytest.raises(oq.ResourceError):
        kernel.tensordot(np.ones((64, 64)), np.ones((64, 64)), axes=0)
    with pytest.raises(oq.ValidationError):
        kernel.tensordot(np.ones((3, 4)), np.ones((5, 6)), axes=1)


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((4, 4), (4, 4)),
        ((3, 5), (4, 2)),
        ((8,), (6,)),
        ((2, 3, 4), (2, 2, 2)),
        ((2, 3), (4,)),
        ((), (3, 3)),
    ],
)
def test_kron_exact_equivalence(shape_a, shape_b):
    rng = np.random.default_rng(404)
    a = rng.standard_normal(shape_a) + 1j * rng.standard_normal(shape_a)
    b = rng.standard_normal(shape_b) + 1j * rng.standard_normal(shape_b)
    kernel = ComputeKernel()
    ref = np.kron(a, b)
    out = kernel.kron(a, b)
    assert out.shape == ref.shape
    assert np.max(np.abs(out - ref)) < 1e-13


def test_kron_budget_enforcement():
    kernel = ComputeKernel(ComputePolicy(max_memory_mb=0.05))
    with pytest.raises(oq.ResourceError):
        kernel.kron(np.ones((32, 32)), np.ones((32, 32)))


def test_svd_exact_and_truncated_randomized():
    rng = np.random.default_rng(505)
    kernel = ComputeKernel()

    # Exact reduced and full SVD on complex matrix
    mat = rng.standard_normal((24, 16)) + 1j * rng.standard_normal((24, 16))
    u, s, vh = kernel.svd(mat, full_matrices=False)
    ref_u, ref_s, ref_vh = np.linalg.svd(mat, full_matrices=False)
    assert np.max(np.abs(s - ref_s)) < 1e-13
    assert np.max(np.abs((u * s) @ vh - mat)) < 1e-13

    # Exact low-rank matrix reconstructed via randomized SVD to machine precision
    u_true, _ = np.linalg.qr(rng.standard_normal((160, 8)))
    v_true, _ = np.linalg.qr(rng.standard_normal((120, 8)))
    s_true = np.linspace(10.0, 1.0, 8)
    low_rank = (u_true * s_true) @ v_true.T
    ru, rs, rvh = kernel.svd(low_rank, rank=8, oversampling=8, n_iter=2, rng=7)
    assert ru.shape == (160, 8)
    assert rs.shape == (8,)
    assert rvh.shape == (8, 120)
    assert np.max(np.abs(rs - s_true)) < 1e-13
    assert np.max(np.abs((ru * rs) @ rvh - low_rank)) < 1e-13

    # Wide low-rank complex matrix
    wide = low_rank.T + 1j * (low_rank.T * 0.5)
    wu, ws, wvh = kernel.svd(wide, rank=8, oversampling=8, n_iter=2, rng=11)
    assert wu.shape == (120, 8)
    assert np.max(np.abs((wu * ws) @ wvh - wide)) < 1e-13

    with pytest.raises(oq.ValidationError):
        kernel.svd(mat, rank=0)
    with pytest.raises(oq.ValidationError):
        kernel.svd(mat, rank=17)


def test_qr_eigh_expm_exact_equivalence():
    rng = np.random.default_rng(606)
    kernel = ComputeKernel()

    # QR
    a = rng.standard_normal((24, 16)) + 1j * rng.standard_normal((24, 16))
    q, r = kernel.qr(a, mode="reduced")
    assert np.max(np.abs(q @ r - a)) < 1e-13
    assert np.max(np.abs(q.conj().T @ q - np.eye(16))) < 1e-13
    r_only = kernel.qr(a, mode="r")
    assert np.max(np.abs(r_only - r)) < 1e-13

    # eigh
    h = rng.standard_normal((24, 24)) + 1j * rng.standard_normal((24, 24))
    h = 0.5 * (h + h.conj().T)
    w, v = kernel.eigh(h)
    ref_w, _ = np.linalg.eigh(h)
    assert np.max(np.abs(w - ref_w)) < 1e-13
    assert np.max(np.abs((v * w) @ v.conj().T - h)) < 1e-13

    # expm general & Hermitian fast path
    g = rng.standard_normal((16, 16)) * 0.25
    exp_g = kernel.expm(g)
    ref_g = scipy.linalg.expm(g)
    assert np.max(np.abs(exp_g - ref_g)) < 1e-13

    exp_h = kernel.expm(h * 0.1, hermitian=True)
    ref_h = scipy.linalg.expm(h * 0.1)
    assert np.max(np.abs(exp_h - ref_h)) < 1e-13

    # Batched expm
    batch_h = np.stack([h * 0.05, h * -0.05])
    exp_bh = kernel.expm(batch_h, hermitian=True)
    assert np.max(np.abs(exp_bh[0] - scipy.linalg.expm(batch_h[0]))) < 1e-13
    assert np.max(np.abs(exp_bh[1] - scipy.linalg.expm(batch_h[1]))) < 1e-13

    # 1x1 expm
    one = np.array([[0.75]])
    assert np.max(np.abs(kernel.expm(one) - np.exp(one))) < 1e-15


def test_finite_edge_cases_and_zero_copy_fast_paths():
    kernel = ComputeKernel()
    # Huge finite values whose sum overflows float64 must still be accepted as finite
    huge = np.array([1e308, 1e308], dtype=np.float64)
    assert kernel.finite(huge) is huge
    # +inf and -inf canceling to NaN must fail
    with pytest.raises(oq.NumericalError):
        kernel.finite(np.array([np.inf, -np.inf]))
    with pytest.raises(oq.NumericalError):
        kernel.finite(np.array([1.0, np.nan]))
    # Empty and integer arrays
    empty = np.array([], dtype=np.float64)
    ints = np.array([1, 2, 3], dtype=np.int64)
    assert kernel.finite(empty) is empty
    assert kernel.finite(ints) is ints

    # Zero-copy asarray and floating_array
    arr64 = np.ones((8, 8), dtype=np.float64)
    assert kernel.asarray(arr64, dtype=np.float64) is arr64
    assert floating_array(arr64) is arr64
    arr16 = np.ones((4,), dtype=np.float16)
    assert floating_array(arr16).dtype == np.float32
    with pytest.raises(oq.ValidationError):
        floating_array(ints)


def test_kernel_ops_delegates_new_linalg_primitives():
    rng = np.random.default_rng(707)
    a = rng.standard_normal((8, 8))
    h = 0.5 * (a + a.T)
    ops = RealOps(h)
    w, v = ops.eigh(h)
    assert np.max(np.abs((v * w) @ v.T - h)) < 1e-13
    q, r = ops.qr(a)
    assert np.max(np.abs(q @ r - a)) < 1e-13
    assert np.max(np.abs(ops.kron(h[:2, :2], h[:2, :2]) - np.kron(h[:2, :2], h[:2, :2]))) < 1e-13
    assert np.max(np.abs(ops.tensordot(a, a, axes=1) - (a @ a))) < 1e-13
    assert np.max(np.abs(ops.expm(h * 0.1, hermitian=True) - scipy.linalg.expm(h * 0.1))) < 1e-13


def test_telemetry_disabled_by_default_and_accurate_when_enabled():
    kernel = ComputeKernel()
    a = np.eye(8)
    kernel.matmul(a, a)
    snap0 = kernel.telemetry_snapshot()
    assert snap0["enabled"] is False
    assert snap0["total_calls"] == 0
    assert snap0["total_bytes"] == 0

    kernel.enable_telemetry(True)
    kernel.matmul(a, a)
    kernel.einsum("ij,jk->ik", a, a)
    kernel.tensordot(a, a, axes=1)
    kernel.kron(a[:2, :2], a[:2, :2])
    kernel.qr(a)
    kernel.eigh(a)
    kernel.expm(a * 0.1, hermitian=True)
    kernel.svd(a)
    kernel.solve(a, np.ones(8))
    kernel.norm(a)

    snap1 = kernel.telemetry_snapshot()
    assert snap1["enabled"] is True
    assert snap1["total_calls"] == 10
    assert snap1["calls"]["matmul"] == 1
    assert snap1["calls"]["einsum"] == 1
    assert snap1["calls"]["tensordot"] == 1
    assert snap1["calls"]["kron"] == 1
    assert snap1["calls"]["qr"] == 1
    assert snap1["calls"]["eigh"] == 1
    assert snap1["calls"]["expm"] == 1
    assert snap1["calls"]["svd"] == 1
    assert snap1["calls"]["solve"] == 1
    assert snap1["calls"]["norm"] == 1
    assert snap1["total_bytes"] > 0

    kernel.reset_telemetry()
    assert kernel.telemetry_snapshot()["total_calls"] == 0
    kernel.enable_telemetry(False)
    kernel.matmul(a, a)
    assert kernel.telemetry_snapshot()["total_calls"] == 0


def test_performance_fast_paths_and_speedups():
    rng = np.random.default_rng(808)
    kernel = ComputeKernel()

    # 1. tensordot GEMM lowering vs np.tensordot
    t4a = rng.standard_normal((8, 8, 8, 8))
    t4b = rng.standard_normal((8, 8, 8, 8))
    t_np_tdot = _median_seconds(lambda: [np.tensordot(t4a, t4b, axes=2) for _ in range(100)])
    t_k_tdot = _median_seconds(lambda: [kernel.tensordot(t4a, t4b, axes=2) for _ in range(100)])
    assert t_k_tdot < t_np_tdot

    # 2. kron fast broadcast-reshape vs np.kron
    g8a = rng.standard_normal((8, 8))
    g8b = rng.standard_normal((8, 8))
    t_np_kron = _median_seconds(lambda: [np.kron(g8a, g8b) for _ in range(500)])
    t_k_kron = _median_seconds(lambda: [kernel.kron(g8a, g8b) for _ in range(500)])
    assert t_k_kron < t_np_kron

    # 3. Randomized truncated SVD vs full SVD on 200x100
    m200 = rng.standard_normal((200, 100))
    t_full = _median_seconds(lambda: kernel.svd(m200, full_matrices=False), repeats=3)
    t_rand = _median_seconds(lambda: kernel.svd(m200, rank=12, rng=0), repeats=3)
    assert t_rand < t_full
