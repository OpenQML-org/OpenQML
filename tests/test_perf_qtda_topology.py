"""Correctness and performance tests for QTDA simplicial complexes and Hodge Laplacians."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla

from openqml.qml.qtda_topology import (
    PersistentTopologyReport,
    QuantumHodgeLaplacian,
    QuantumTopologicalFeatureExtractor,
    SimplicialComplex,
)


def _reference_vr(
    points: np.ndarray,
    radius: float,
    tol: float = 0.0,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], list[tuple[int, int, int, int]]]:
    n = points.shape[0]
    pts = points - np.mean(points, axis=0, keepdims=True)
    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    thresh = radius + tol

    adj: list[set[int]] = [set() for _ in range(n)]
    edges: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] <= thresh:
                edges.append((i, j))
                adj[i].add(j)

    tris: list[tuple[int, int, int]] = []
    for i, j in edges:
        for k in sorted(adj[i].intersection(adj[j])):
            if k > j:
                tris.append((i, j, k))

    tets: list[tuple[int, int, int, int]] = []
    for i, j, k in tris:
        for fourth in sorted(adj[i].intersection(adj[j], adj[k])):
            if fourth > k:
                tets.append((i, j, k, fourth))
    return edges, tris, tets


def _reference_boundaries(
    n_v: int,
    edges: tuple[tuple[int, int], ...],
    tris: tuple[tuple[int, int, int], ...],
    tets: tuple[tuple[int, int, int, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b1 = np.zeros((n_v, len(edges)), dtype=np.float64)
    for c, (i, j) in enumerate(edges):
        b1[i, c] = -1.0
        b1[j, c] = 1.0

    edge_idx = {e: idx for idx, e in enumerate(edges)}
    b2 = np.zeros((len(edges), len(tris)), dtype=np.float64)
    for c, (i, j, k) in enumerate(tris):
        b2[edge_idx[(j, k)], c] = 1.0
        b2[edge_idx[(i, k)], c] = -1.0
        b2[edge_idx[(i, j)], c] = 1.0

    tri_idx = {t: idx for idx, t in enumerate(tris)}
    b3 = np.zeros((len(tris), len(tets)), dtype=np.float64)
    for c, (i, j, k, fourth) in enumerate(tets):
        b3[tri_idx[(j, k, fourth)], c] = 1.0
        b3[tri_idx[(i, k, fourth)], c] = -1.0
        b3[tri_idx[(i, j, fourth)], c] = 1.0
        b3[tri_idx[(i, j, k)], c] = -1.0

    return b1, b2, b3


def _reference_hodge_laplacians(
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d0 = b1 @ b1.T
    d0 = 0.5 * (d0 + d0.T)
    if b1.shape[1] == 0:
        d1 = np.zeros((0, 0), dtype=np.float64)
    else:
        d1 = b1.T @ b1 + (b2 @ b2.T if b2.shape[1] > 0 else 0.0)
        d1 = 0.5 * (d1 + d1.T)
    if b2.shape[1] == 0:
        d2 = np.zeros((0, 0), dtype=np.float64)
    else:
        d2 = b2.T @ b2 + (b3 @ b3.T if b3.shape[1] > 0 else 0.0)
        d2 = 0.5 * (d2 + d2.T)
    return d0, d1, d2


def test_lazy_imports_clean_subprocess() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.qml, openqml.qml.qtda_topology; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = sorted(forbidden.intersection(sys.modules)); "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n_pts,dim,radius", [(1, 3, 0.5), (12, 2, 0.0), (24, 2, 0.75), (28, 3, 1.35)])
def test_vietoris_rips_and_boundaries_exact_equivalence(n_pts: int, dim: int, radius: float) -> None:
    rng = np.random.default_rng(100 + n_pts + dim)
    pts = rng.normal(0.0, 1.0, (n_pts, dim))
    sc = SimplicialComplex.from_point_cloud(pts, radius=radius)

    ref_e, ref_t, ref_q = _reference_vr(pts, radius=radius)
    assert sc.edges == tuple(ref_e)
    assert sc.triangles == tuple(ref_t)
    assert sc.tetrahedra == tuple(ref_q)
    assert sc.euler_characteristic == n_pts - len(ref_e) + len(ref_t) - len(ref_q)

    ref_b1, ref_b2, ref_b3 = _reference_boundaries(n_pts, sc.edges, sc.triangles, sc.tetrahedra)
    assert np.array_equal(sc.boundary_1, ref_b1)
    assert np.array_equal(sc.boundary_2, ref_b2)
    assert np.array_equal(sc.boundary_3, ref_b3)
    assert np.array_equal(sc.boundary_1_sparse.toarray(), ref_b1)
    assert np.array_equal(sc.boundary_2_sparse.toarray(), ref_b2)
    assert np.array_equal(sc.boundary_3_sparse.toarray(), ref_b3)
    assert sc.chain_complex_residual() == 0.0
    assert sc.verify_chain_complex()


def test_extreme_coordinate_scales_and_duplicate_points() -> None:
    base = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=np.float64)
    for scale in (1e-120, 1e120):
        sc = SimplicialComplex.from_point_cloud(base * scale, radius=1.01 * scale)
        assert sc.f_vector == (3, 3, 1)
    dup = np.zeros((5, 3), dtype=np.float64)
    sc_dup = SimplicialComplex.from_point_cloud(dup, radius=0.0)
    assert sc_dup.num_edges == 10
    assert sc_dup.num_triangles == 10
    assert sc_dup.num_tetrahedra == 5


def test_returned_matrix_copies_are_isolated() -> None:
    sc = SimplicialComplex(
        4,
        edges=[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        triangles=[(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
        tetrahedra=[(0, 1, 2, 3)],
    )
    b1 = sc.boundary_1
    b1[:] = 999.0
    assert np.max(np.abs(sc.boundary_1)) == 1.0

    b1_sp = sc.boundary_1_sparse
    b1_sp.data[:] = 42.0
    assert np.max(np.abs(sc.boundary_1_sparse.data)) == 1.0

    hodge = QuantumHodgeLaplacian(sc)
    d0 = hodge.delta_0
    d0[:] = -5.0
    assert np.allclose(hodge.delta_0, hodge.laplacian(0))
    l1_sp = hodge.laplacian_sparse(1)
    l1_sp.data[:] = 0.0
    assert np.linalg.norm(hodge.delta_1) > 0.0


def test_hodge_laplacian_spectral_equivalence_across_regimes() -> None:
    rng = np.random.default_rng(7)

    # Regime A: dense 3D complex with vertices, edges, triangles, tetrahedra
    pts_3d = rng.normal(0.0, 1.0, (28, 3))
    sc_3d = SimplicialComplex.from_point_cloud(pts_3d, radius=1.35)

    # Regime B: graph with n1 > 64 and n2 == 0 (exercises k=1 zero-triangle Hodge split)
    edges_no_tri = [(i, (i + 1) % 70) for i in range(70)] + [(i, (i + 3) % 70) for i in range(20)]
    sc_graph = SimplicialComplex(70, edges=edges_no_tri)

    # Regime C: n1 > 64 with 0 < n2 < 0.75 * n1 (exercises k=1 small-up Hodge split)
    edges_mid = list(edges_no_tri) + [(0, 2), (1, 3), (2, 4), (3, 5)]
    tris_mid = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)]
    sc_mid = SimplicialComplex(70, edges=edges_mid, triangles=tris_mid)

    for sc in (sc_3d, sc_graph, sc_mid):
        b1, b2, b3 = _reference_boundaries(sc.num_vertices, sc.edges, sc.triangles, sc.tetrahedra)
        ref_laps = _reference_hodge_laplacians(b1, b2, b3)
        hodge = QuantumHodgeLaplacian(sc)

        for k in (0, 1, 2):
            assert np.allclose(hodge.laplacian(k), ref_laps[k], atol=1e-12)
            assert np.allclose(hodge.laplacian_sparse(k).toarray(), ref_laps[k], atol=1e-12)
            assert hodge.is_symmetric_psd(k)

            ref_ev = (
                np.maximum(np.linalg.eigvalsh(ref_laps[k]), 0.0)
                if ref_laps[k].shape[0] > 0
                else np.zeros((0,), dtype=np.float64)
            )
            got_ev = hodge.eigenvalues(k)
            assert np.allclose(got_ev, ref_ev, atol=1e-10)

            ref_betti = int(np.sum(np.abs(ref_ev) <= 1e-9)) if ref_ev.size > 0 else 0
            assert hodge.betti_number(k) == ref_betti

            ref_pos = ref_ev[ref_ev > 1e-9]
            ref_gap = float(ref_pos[0]) if ref_pos.size > 0 else 0.0
            assert abs(hodge.spectral_gap(k) - ref_gap) <= 1e-10

            for t in (0.0, 0.25, 1.5):
                ref_ht = float(np.sum(np.exp(-t * ref_ev))) if ref_ev.size > 0 else 0.0
                assert abs(hodge.heat_kernel_trace(k, t) - ref_ht) <= 1e-10

        # Also check tolerance sensitivity when custom large tol is requested
        ref_ev0 = np.maximum(np.linalg.eigvalsh(ref_laps[0]), 0.0)
        assert hodge.betti_number(0, tol=1.5) == int(np.sum(np.abs(ref_ev0) <= 1.5))


def test_large_sparse_betti_and_shifted_lanczos_spectral_gap() -> None:
    rng = np.random.default_rng(42)
    theta = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)]) + rng.normal(0.0, 0.05, (60, 2))
    sc = SimplicialComplex.from_point_cloud(pts, radius=0.65)
    assert sc.num_edges > 200
    assert sc.num_triangles > 512

    hodge_sparse = QuantumHodgeLaplacian(sc)
    # Query betti_number(2) BEFORE eigenvalues(2) to exercise _sparse_integer_rank path
    b0 = hodge_sparse.betti_number(0)
    b1 = hodge_sparse.betti_number(1)
    b2 = hodge_sparse.betti_number(2)
    # Query spectral_gap(1) BEFORE eigenvalues(1) to exercise shifted eigsh path
    hodge_gap = QuantumHodgeLaplacian(sc)
    gap1_sparse = hodge_gap.spectral_gap(1)

    # Compare against exact dense eigvalsh reference
    ref_ev0 = np.maximum(np.linalg.eigvalsh(hodge_sparse.delta_0), 0.0)
    ref_ev1 = np.maximum(np.linalg.eigvalsh(hodge_sparse.delta_1), 0.0)
    ref_ev2 = np.maximum(np.linalg.eigvalsh(hodge_sparse.delta_2), 0.0)

    assert b0 == int(np.sum(np.abs(ref_ev0) <= 1e-9))
    assert b1 == int(np.sum(np.abs(ref_ev1) <= 1e-9))
    assert b2 == int(np.sum(np.abs(ref_ev2) <= 1e-9))
    assert (b0, b1, b2) == (1, 1, 0)

    ref_gap1 = float(ref_ev1[ref_ev1 > 1e-9][0])
    assert abs(gap1_sparse - ref_gap1) <= 1e-10


def test_quantum_evolution_and_loschmidt_echo_equivalence() -> None:
    sc = SimplicialComplex(
        5,
        edges=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)],
        triangles=[(0, 1, 2)],
    )
    hodge = QuantumHodgeLaplacian(sc)
    d1 = hodge.delta_1
    t = 0.73

    u_got = hodge.evolution_operator(1, t, pad_to_power_of_two=False)
    u_ref = sla.expm(-1j * t * d1)
    assert np.allclose(u_got, u_ref, atol=1e-10)
    assert np.allclose(u_got.conj().T @ u_got, np.eye(d1.shape[0]), atol=1e-12)

    u_zero = hodge.evolution_operator(1, 0.0, pad_to_power_of_two=False)
    assert np.allclose(u_zero, np.eye(d1.shape[0]), atol=1e-12)

    u_large_t = hodge.evolution_operator(1, 1e160, pad_to_power_of_two=False)
    assert np.allclose(u_large_t.conj().T @ u_large_t, np.eye(d1.shape[0]), atol=1e-11)

    psi0 = np.array([1.0, 2.0j, -0.5, 0.25, 1.0 - 0.5j, 0.0], dtype=np.complex128)
    psi0 = psi0 / np.linalg.norm(psi0)
    evolved = hodge.simulate_quantum_evolution(1, t, initial_state=psi0)
    expected_sub = u_ref @ psi0
    assert np.allclose(evolved[: d1.shape[0]], expected_sub, atol=1e-10)

    echo_got = hodge.quantum_loschmidt_echo(1, t, initial_state=psi0)
    echo_ref = float(abs(np.vdot(psi0, expected_sub)) ** 2)
    assert abs(echo_got - echo_ref) <= 1e-10


def test_persistent_filtration_equivalence_and_rigid_invariance() -> None:
    rng = np.random.default_rng(123)
    theta = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)]) + rng.normal(0.0, 0.04, (18, 2))
    # Include r=0.0 (zero-edge fast path) and closely spaced radii (duplicate-edge-count fast path)
    radii = np.array([0.0, 0.01, 0.35, 0.55, 0.5500001, 0.85, 1.25], dtype=np.float64)
    times = (0.1, 0.5, 1.0, 2.0)

    ext = QuantumTopologicalFeatureExtractor(radii=radii, diffusion_times=times)
    rep = ext.extract(pts)
    assert isinstance(rep, PersistentTopologyReport)
    assert rep.max_chain_complex_residual == 0.0

    # Verify every single scale against direct per-scale reference
    for i, r in enumerate(radii):
        ref_e, ref_t, ref_q = _reference_vr(pts, float(r))
        b1, b2, b3 = _reference_boundaries(pts.shape[0], tuple(ref_e), tuple(ref_t), tuple(ref_q))
        d0, d1, _ = _reference_hodge_laplacians(b1, b2, b3)
        ev0 = np.maximum(np.linalg.eigvalsh(d0), 0.0)
        ev1 = np.maximum(np.linalg.eigvalsh(d1), 0.0) if d1.shape[0] > 0 else np.zeros((0,))

        assert rep.betti_0_curve[i] == int(np.sum(np.abs(ev0) <= 1e-9))
        assert rep.betti_1_curve[i] == (int(np.sum(np.abs(ev1) <= 1e-9)) if ev1.size > 0 else 0)
        assert rep.euler_characteristic_curve[i] == pts.shape[0] - len(ref_e) + len(ref_t) - len(ref_q)

        for j, t_val in enumerate(times):
            ht0 = float(np.sum(np.exp(-t_val * ev0)))
            ht1 = float(np.sum(np.exp(-t_val * ev1))) if ev1.size > 0 else 0.0
            assert abs(rep.heat_trace_0[i, j] - ht0) <= 1e-10
            assert abs(rep.heat_trace_1[i, j] - ht1) <= 1e-10

    # Verify rigid-motion invariance under O(2) rotation + translation
    angle = 1.2345
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    trans = np.array([17.5, -42.25])
    ok, max_diff = ext.verify_rigid_invariance(pts, rot, trans, atol=1e-11)
    assert ok and max_diff < 1e-11

    # Verify fit_transform on 3D batch and variable-size sequence
    batch = np.stack([pts, pts @ rot.T + trans], axis=0)
    feats = ext.fit_transform(batch)
    assert feats.shape[0] == 2
    assert np.allclose(feats[0], feats[1], atol=1e-10)


def test_perf_benchmarks_qtda_workloads() -> None:
    rng = np.random.default_rng(42)
    theta = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    pts_circle = np.column_stack([np.cos(theta), np.sin(theta)]) + rng.normal(0.0, 0.05, (60, 2))

    t0 = time.perf_counter()
    sc = SimplicialComplex.from_point_cloud(pts_circle, radius=0.65)
    vr_ms = (time.perf_counter() - t0) * 1000.0
    assert sc.f_vector == (60, 349, 850, 1115)
    assert vr_ms < 200.0

    t0 = time.perf_counter()
    res = sc.chain_complex_residual()
    res_ms = (time.perf_counter() - t0) * 1000.0
    assert res == 0.0
    assert res_ms < 100.0

    t0 = time.perf_counter()
    hodge = QuantumHodgeLaplacian(sc)
    b0, b1 = hodge.betti_numbers()
    gap1 = hodge.spectral_gap(1)
    hodge_ms = (time.perf_counter() - t0) * 1000.0
    assert (b0, b1) == (1, 1)
    assert gap1 > 0.0
    assert hodge_ms < 250.0

    theta_s = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    pts_sweep = np.column_stack([np.cos(theta_s), np.sin(theta_s)]) + rng.normal(0.0, 0.04, (32, 2))
    ext = QuantumTopologicalFeatureExtractor(
        radii=np.linspace(0.15, 0.95, 10),
        diffusion_times=(0.1, 0.5, 1.0, 2.0),
    )
    t0 = time.perf_counter()
    rep = ext.extract(pts_sweep)
    sweep_ms = (time.perf_counter() - t0) * 1000.0
    assert rep.betti_1_curve[-1] == 1
    assert sweep_ms < 300.0
