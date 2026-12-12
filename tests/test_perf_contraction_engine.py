"""Numerical parity and wall-clock benchmarks for the BLAS-GEMM contraction engine."""

import time

import numpy as np
import pytest

import openqml as q
from openqml.compute._contraction import (
    BinaryGEMMPlan,
    TensorNetworkPlan,
    clear_contraction_cache,
    contract,
    contract_path,
)


def _rand(rng, shape, dtype, scale=1.0):
    if np.issubdtype(dtype, np.complexfloating):
        arr = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        arr = rng.normal(size=shape)
    return (arr * scale).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "eq,shapes",
    [
        # Standard GEMM & implicit output
        ("ij,jk->ik", [(12, 16), (16, 10)]),
        ("ij,jk", [(12, 16), (16, 10)]),
        # Contiguous MPS bond contraction (identity permutation fast path)
        ("ijk,klm->ijlm", [(16, 2, 16), (16, 2, 16)]),
        # Non-contiguous MPO-MPS and 2-qubit / 3-qubit gate contractions
        ("abcd,ebf->aefcd", [(6, 2, 2, 6), (6, 2, 6)]),
        ("pqrs,lrsm->lpqm", [(2, 2, 2, 2), (12, 2, 2, 12)]),
        ("abcdef,ldefr->labcr", [(2, 2, 2, 2, 2, 2), (8, 2, 2, 2, 8)]),
        # Batched GEMM & multi-axis batch collapse to 3D GEMM
        ("bij,bjk->bik", [(16, 12, 14), (16, 14, 10)]),
        ("abij,abjk->abik", [(4, 3, 8, 10), (4, 3, 10, 6)]),
        # Broadcast ellipsis batched contraction
        ("...ij,...jk->...ik", [(4, 1, 8, 12), (1, 3, 12, 6)]),
        # Inner product, outer product, Hadamard
        ("ijk,ijk->", [(6, 5, 4), (6, 5, 4)]),
        ("ij,kl->ijkl", [(5, 4), (3, 6)]),
        ("i,j->ij", [(9,), (7,)]),
        ("ijk,ijk->ijk", [(5, 4, 3), (5, 4, 3)]),
        ("ij,ji->ij", [(6, 6), (6, 6)]),
        # Operand-only reduction and repeated-index binary
        ("ij,jk->k", [(8, 10), (10, 6)]),
        ("ii,ij->j", [(8, 8), (8, 6)]),
    ],
)
def test_binary_and_batched_contractions_parity(dtype, eq, shapes):
    rng = np.random.default_rng(101)
    ops = [_rand(rng, s, dtype, scale=0.25) for s in shapes]
    expected = np.einsum(eq, *ops)
    actual = contract(eq, *ops)
    assert actual.shape == np.asarray(expected).shape
    assert np.max(np.abs(actual - expected)) < 1e-12


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "eq,shape",
    [
        ("ii->", (12, 12)),
        ("ii", (12, 12)),
        ("ii->i", (12, 12)),
        ("iij->j", (8, 8, 5)),
        ("ijk->kji", (4, 5, 6)),
        ("ijk->ik", (4, 5, 6)),
        ("ijk->ijk", (4, 5, 6)),
    ],
)
def test_unary_trace_diagonal_transpose_parity(dtype, eq, shape):
    rng = np.random.default_rng(202)
    op = _rand(rng, shape, dtype, scale=0.3)
    expected = np.einsum(eq, op)
    actual = contract(eq, op)
    assert actual.shape == np.asarray(expected).shape
    assert np.max(np.abs(actual - expected)) < 1e-12


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("optimize", [True, "optimal", "greedy", False])
def test_multi_tensor_4_to_8_networks_parity(dtype, optimize):
    rng = np.random.default_rng(303)

    # 4-tensor trace ring
    ring4 = [_rand(rng, (8, 8), dtype, scale=0.3) for _ in range(4)]
    eq4 = "ab,bc,cd,da->"
    expected4 = np.einsum(eq4, *ring4, optimize=True)
    actual4 = contract(eq4, *ring4, optimize=optimize)
    assert np.max(np.abs(actual4 - expected4)) < 1e-12

    # 5-tensor MPS open chain
    chain5 = [
        _rand(rng, (2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2), dtype, scale=0.3),
    ]
    eq5 = "ia,ajb,bkc,cld,dm->ijklm"
    expected5 = np.einsum(eq5, *chain5, optimize=True)
    actual5 = contract(eq5, *chain5, optimize=optimize)
    assert actual5.shape == expected5.shape
    assert np.max(np.abs(actual5 - expected5)) < 1e-12

    # 6-tensor MPS chain
    chain6 = [
        _rand(rng, (2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2, 8), dtype, scale=0.3),
        _rand(rng, (8, 2), dtype, scale=0.3),
    ]
    eq6 = "ia,ajb,bkc,cld,dme,en->ijklmn"
    expected6 = np.einsum(eq6, *chain6, optimize=True)
    actual6 = contract(eq6, *chain6, optimize=optimize)
    assert actual6.shape == expected6.shape
    assert np.max(np.abs(actual6 - expected6)) < 1e-12

    # 8-tensor MPS-MPS scalar overlap (4 ket + 4 bra tensors)
    ket = [
        _rand(rng, (2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2), dtype, scale=0.3),
    ]
    bra = [
        _rand(rng, (2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2, 6), dtype, scale=0.3),
        _rand(rng, (6, 2), dtype, scale=0.3),
    ]
    eq8 = "ia,ajb,bkc,cl,id,dje,ekf,fl->"
    if optimize != "optimal":
        expected8 = np.einsum(eq8, *(ket + bra), optimize=True)
        actual8 = contract(eq8, *(ket + bra), optimize=optimize)
        assert np.max(np.abs(actual8 - expected8)) < 1e-12


def test_canonical_plan_caching_and_zero_copy_gemm_properties():
    clear_contraction_cache()
    # Isomorphic equations share the exact same BinaryGEMMPlan object
    p1 = BinaryGEMMPlan.compile(("i", "j", "k"), ("k", "l", "m"), ("i", "j", "l", "m"), (16, 2, 16), (16, 2, 16))
    p2 = BinaryGEMMPlan.compile(("a", "b", "c"), ("c", "d", "e"), ("a", "b", "d", "e"), (16, 2, 16), (16, 2, 16))
    assert p1 is p2
    assert p1.left_is_id and p1.right_is_id and p1.out_is_id and p1.is_fast_id
    assert p1.left_mat_shape == (32, 16)
    assert p1.right_mat_shape == (16, 32)

    # Multi-axis batch dimensions collapse to 3D (B, M, K) @ (B, K, N)
    pb = BinaryGEMMPlan.compile(
        ("a", "b", "i", "j"), ("a", "b", "j", "k"), ("a", "b", "i", "k"), (4, 3, 8, 10), (4, 3, 10, 6)
    )
    assert pb.is_fast_id
    assert pb.left_mat_shape == (12, 8, 10)
    assert pb.right_mat_shape == (12, 10, 6)

    # Exact DP path reduces FLOPs dramatically on asymmetric matrix chain
    rng = np.random.default_rng(7)
    mats = [
        rng.normal(size=(64, 4)),
        rng.normal(size=(4, 64)),
        rng.normal(size=(64, 4)),
        rng.normal(size=(4, 64)),
    ]
    _, info_opt = contract_path("ab,bc,cd,de->ae", *mats, optimize="optimal")
    _, info_naive = contract_path("ab,bc,cd,de->ae", *mats, optimize=False)
    assert info_opt["flops"] < info_naive["flops"]


def test_pytorch_compatibility_and_autograd_parity():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(404)

    for dtype in (torch.float64, torch.complex128):
        np_dtype = np.float64 if dtype is torch.float64 else np.complex128
        a_np = _rand(rng, (8, 2, 8), np_dtype, scale=0.3)
        b_np = _rand(rng, (8, 2, 8), np_dtype, scale=0.3)
        a_t = torch.tensor(a_np, dtype=dtype, requires_grad=True)
        b_t = torch.tensor(b_np, dtype=dtype, requires_grad=True)

        out = contract("ijk,klm->ijlm", a_t, b_t)
        ref = torch.einsum("ijk,klm->ijlm", a_t, b_t)
        assert torch.max(torch.abs(out - ref)).item() < 1e-12

        # Verify autograd gradients match torch.einsum
        loss_c = (out.abs() ** 2).sum() if dtype is torch.complex128 else (out**2).sum()
        ga_c, gb_c = torch.autograd.grad(loss_c, (a_t, b_t))
        loss_r = (ref.abs() ** 2).sum() if dtype is torch.complex128 else (ref**2).sum()
        ga_r, gb_r = torch.autograd.grad(loss_r, (a_t, b_t))
        assert torch.max(torch.abs(ga_c - ga_r)).item() < 1e-12
        assert torch.max(torch.abs(gb_c - gb_r)).item() < 1e-12

    # Batched GEMM & 4-tensor chain in PyTorch
    x = torch.tensor(_rand(rng, (6, 8, 10), np.float64, scale=0.3), requires_grad=True)
    y = torch.tensor(_rand(rng, (6, 10, 5), np.float64, scale=0.3), requires_grad=True)
    assert torch.max(torch.abs(contract("bij,bjk->bik", x, y) - torch.einsum("bij,bjk->bik", x, y))).item() < 1e-12

    ring = [torch.tensor(_rand(rng, (6, 6), np.float64, scale=0.3)) for _ in range(4)]
    assert torch.max(torch.abs(contract("ab,bc,cd,da->", *ring) - torch.einsum("ab,bc,cd,da->", *ring))).item() < 1e-12


def test_tensor_network_plan_fast_flat_parity():
    rng = np.random.default_rng(505)
    builder = q.CircuitBuilder(6)
    theta = q.Parameter("theta")
    for _ in range(3):
        for i in range(6):
            builder.ry(theta * (i + 1) / 6, i).rz(float(rng.normal()), i)
        for i in range(0, 6, 2):
            builder.rxx(float(rng.normal()), i, i + 1)
    circ = builder.build()
    obs = (q.PauliString("Z" * 6), q.PauliString("X" + "Z" * 5))
    plan = TensorNetworkPlan(circ, obs, optimizer="greedy")
    vals = {"theta": np.array([-0.4, 0.25, 0.8])}
    expected = q.expectations(circ, obs, vals, backend="numpy")
    actual = plan.evaluate(vals)
    assert np.max(np.abs(actual - expected)) < 1e-12


def test_wall_clock_benchmark_binary_and_multi_tensor():
    rng = np.random.default_rng(606)
    A_mps = _rand(rng, (32, 2, 32), np.complex128, scale=0.125)
    B_mps = _rand(rng, (32, 2, 32), np.complex128, scale=0.125)
    A_bat = _rand(rng, (32, 24, 32), np.complex128, scale=0.125)
    B_bat = _rand(rng, (32, 32, 24), np.complex128, scale=0.125)
    chain6 = [
        _rand(rng, (2, 16), np.complex128, scale=0.15),
        _rand(rng, (16, 2, 16), np.complex128, scale=0.15),
        _rand(rng, (16, 2, 16), np.complex128, scale=0.15),
        _rand(rng, (16, 2, 16), np.complex128, scale=0.15),
        _rand(rng, (16, 2, 16), np.complex128, scale=0.15),
        _rand(rng, (16, 2), np.complex128, scale=0.15),
    ]
    eq6 = "ia,ajb,bkc,cld,dme,en->ijklmn"

    def measure(fn, iters):
        fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) / iters

    t_mps_np = measure(lambda: np.einsum("ijk,klm->ijlm", A_mps, B_mps), 150)
    t_mps_fast = measure(lambda: contract("ijk,klm->ijlm", A_mps, B_mps), 150)

    t_bat_np = measure(lambda: np.einsum("bij,bjk->bik", A_bat, B_bat), 150)
    t_bat_fast = measure(lambda: contract("bij,bjk->bik", A_bat, B_bat), 150)

    t_net_np = measure(lambda: np.einsum(eq6, *chain6, optimize=True), 60)
    t_net_fast = measure(lambda: contract(eq6, *chain6), 60)

    # Cached BLAS GEMM / batched GEMM / multi-tensor path must beat np.einsum decisively.
    assert t_mps_fast < t_mps_np
    assert t_bat_fast < t_bat_np
    assert t_net_fast < t_net_np
