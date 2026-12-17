"""Regression tests for QML layers, Lindblad solver, MPO pruning, QUBO caching, and exports."""

from __future__ import annotations

from collections import OrderedDict
from unittest.mock import patch

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.qml import equivariant
from openqml.qml.lindblad import lindblad_steady_state
from openqml.qml.mps_layer import RiemannianMPOLayer
from openqml.qml.qco_solver import DifferentiableQUBOLayer

# ---------------------------------------------------------------------------
# 1. RiemannianMPOLayer rank-consistent orthogonalization & riemannian_step
# ---------------------------------------------------------------------------


def test_riemannian_mpo_exceeding_local_dim_product_3_modes():
    """RiemannianMPOLayer handles max_bond exceeding local mode dimension product."""
    rng = np.random.default_rng(7)
    out_dims = (2, 2, 2)
    in_dims = (2, 2, 2)
    max_bond = 6

    # Explicitly construct cores whose internal bond (6) exceeds o_k * i_k = 4.
    cores = [
        rng.normal(scale=0.3, size=(1, 2, 2, max_bond)),
        rng.normal(scale=0.3, size=(max_bond, 2, 2, max_bond)),
        rng.normal(scale=0.3, size=(max_bond, 2, 2, 1)),
    ]
    layer = RiemannianMPOLayer(cores=cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond)
    w_before = layer.to_dense().copy()

    u_cores, v_cores = layer._left_right_orthogonal_factors()
    assert [c.shape for c in u_cores] == [c.shape for c in v_cores]

    # Verify left-orthogonality of U_0..U_{L-2} and right-orthogonality of V_1..V_{L-1}.
    for k in range(layer.n_modes - 1):
        r_l, o_k, i_k, r_r = u_cores[k].shape
        u_mat = u_cores[k].reshape(r_l * o_k * i_k, r_r)
        np.testing.assert_allclose(u_mat.T @ u_mat, np.eye(r_r), atol=1e-12)
    for k in range(1, layer.n_modes):
        r_l, o_k, i_k, r_r = v_cores[k].shape
        v_mat = v_cores[k].reshape(r_l, o_k * i_k * r_r)
        np.testing.assert_allclose(v_mat @ v_mat.T, np.eye(r_l), atol=1e-12)

    # Both factorizations must reconstruct the exact same dense matrix.
    u_layer = RiemannianMPOLayer(
        cores=u_cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond
    )
    v_layer = RiemannianMPOLayer(
        cores=v_cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond
    )
    np.testing.assert_allclose(u_layer.to_dense(), w_before, atol=1e-12)
    np.testing.assert_allclose(v_layer.to_dense(), w_before, atol=1e-12)

    # For (2,2,2) x (2,2,2) with max_bond=6 >= 4, the MPO manifold covers full 8x8 space,
    # so tangent projection equals the full dense ambient gradient.
    grad = rng.normal(size=(8, 8))
    lr = 0.05
    tangent_norm = layer.riemannian_step(grad, lr=lr)
    np.testing.assert_allclose(tangent_norm, np.linalg.norm(grad), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(layer.to_dense(), w_before - lr * grad, rtol=1e-10, atol=1e-10)


def test_riemannian_mpo_exceeding_boundary_dim_4_modes_decreases_loss():
    """4-mode MPO with max_bond > boundary mode dim shrinks boundary bonds consistently."""
    rng = np.random.default_rng(19)
    out_dims = (2, 2, 2, 2)
    in_dims = (2, 2, 2, 2)
    max_bond = 6

    cores = [
        rng.normal(scale=0.2, size=(1, 2, 2, max_bond)),
        rng.normal(scale=0.2, size=(max_bond, 2, 2, max_bond)),
        rng.normal(scale=0.2, size=(max_bond, 2, 2, max_bond)),
        rng.normal(scale=0.2, size=(max_bond, 2, 2, 1)),
    ]
    layer = RiemannianMPOLayer(cores=cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond)
    u_cores, v_cores = layer._left_right_orthogonal_factors()
    assert [c.shape for c in u_cores] == [c.shape for c in v_cores]

    target = rng.normal(scale=0.2, size=(16, 16))
    w0 = layer.to_dense()
    loss0 = 0.5 * float(np.sum((w0 - target) ** 2))
    grad = w0 - target
    tnorm = layer.riemannian_step(grad, lr=0.05)
    assert tnorm > 0.0
    w1 = layer.to_dense()
    loss1 = 0.5 * float(np.sum((w1 - target) ** 2))
    assert loss1 < loss0


# ---------------------------------------------------------------------------
# 2. lindblad_steady_state raises RuntimeError on GMRES non-convergence
# ---------------------------------------------------------------------------


def test_lindblad_steady_state_raises_on_gmres_nonconvergence():
    """lindblad_steady_state must raise RuntimeError when GMRES fails to converge."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

    # Normal convergence still succeeds cleanly (|1> -> |0> damping relaxes to |0><0|).
    rho_ss = lindblad_steady_state(0.5 * sz, jump_ops=[sm], rates=[0.4])
    assert rho_ss.shape == (2, 2)
    np.testing.assert_allclose(np.trace(rho_ss), 1.0, atol=1e-10)
    np.testing.assert_allclose(rho_ss, np.diag([1.0, 0.0]), atol=1e-8)

    # Simulated non-convergence (info > 0) raises RuntimeError with diagnostic fields.
    def legacy_solver(linop, b, *, tol, **kwargs):
        assert tol == 1e-10 and "rtol" not in kwargs
        return np.zeros_like(b), 7

    def current_solver(linop, b, *, rtol, **kwargs):
        assert rtol == 1e-10 and "tol" not in kwargs
        return np.zeros_like(b), 7

    for solver in (legacy_solver, current_solver):
        with (
            patch("scipy.sparse.linalg.gmres", solver),
            pytest.raises(
                RuntimeError,
                match=(
                    r"GMRES did not converge in lindblad_steady_state \(info=7, maxiter=12, "
                    r"tol=1e-10\)\."
                ),
            ),
        ):
            lindblad_steady_state(0.5 * sz, jump_ops=[sm], rates=[0.4], maxiter=12, tol=1e-10)

    # Real non-convergence on a larger random dissipative system with maxiter=1, restart=1.
    rng = np.random.default_rng(42)
    d = 8
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h = 0.5 * (a + a.conj().T)
    jump = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    with pytest.raises(RuntimeError, match="GMRES did not converge in lindblad_steady_state"):
        lindblad_steady_state(h, jump_ops=[jump], rates=[0.1], tol=1e-15, maxiter=1, restart=1)


# ---------------------------------------------------------------------------
# 3. prune_mpo_ranks preserves requires_grad on MPOLinear cores
# ---------------------------------------------------------------------------


def test_prune_mpo_ranks_preserves_requires_grad():
    """prune_mpo_ranks preserves frozen, trainable, and mixed requires_grad states."""
    pytest.importorskip("torch")
    from openqml.qml.ecosystem import MPOLinear
    from openqml.qml.ecosystem_optimizers import prune_mpo_ranks

    # All-frozen MPOLinear
    frozen_layer = MPOLinear(8, 8, bond_dim=4, n_modes=3)
    for core in frozen_layer.cores:
        core.requires_grad_(False)
    prune_mpo_ranks(frozen_layer, energy_threshold=0.95)
    assert all(not core.requires_grad for core in frozen_layer.cores)

    # All-trainable MPOLinear
    trainable_layer = MPOLinear(8, 8, bond_dim=4, n_modes=3)
    assert all(core.requires_grad for core in trainable_layer.cores)
    prune_mpo_ranks(trainable_layer, energy_threshold=0.95)
    assert all(core.requires_grad for core in trainable_layer.cores)

    # Mixed requires_grad per core
    mixed_layer = MPOLinear(8, 8, bond_dim=4, n_modes=3)
    flags = [False, True, False]
    for core, flag in zip(mixed_layer.cores, flags, strict=False):
        core.requires_grad_(flag)
    prune_mpo_ranks(mixed_layer, energy_threshold=0.95)
    assert [bool(core.requires_grad) for core in mixed_layer.cores] == flags


# ---------------------------------------------------------------------------
# 4. DifferentiableQUBOLayer._quad_cache bounded LRU eviction
# ---------------------------------------------------------------------------


def test_differentiable_qubo_layer_quad_cache_lru_bounded():
    """DifferentiableQUBOLayer._quad_cache is a bounded OrderedDict LRU cache."""
    default_layer = DifferentiableQUBOLayer()
    assert default_layer.max_cache_size == 64
    assert isinstance(default_layer._quad_cache, OrderedDict)

    with pytest.raises(ValidationError):
        DifferentiableQUBOLayer(max_cache_size=0)
    with pytest.raises(ValidationError):
        DifferentiableQUBOLayer(max_cache_size=True)

    layer = DifferentiableQUBOLayer(temperature=0.5, max_cache_size=4)
    c = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    qs = [np.diag([float(i + 1), -0.5 * i, 0.25 * i]) for i in range(10)]

    # Insert 4 distinct Q matrices -> fills cache to capacity.
    for q in qs[:4]:
        layer.forward(c, Q=q)
    assert len(layer._quad_cache) == 4
    keys_after_4 = list(layer._quad_cache.keys())

    # Access qs[0] again -> moves keys_after_4[0] to MRU end.
    layer.forward(c, Q=qs[0])
    assert list(layer._quad_cache.keys())[-1] == keys_after_4[0]

    # Insert qs[4] -> evicts oldest unused (keys_after_4[1]), keeping qs[0].
    layer.forward(c, Q=qs[4])
    assert len(layer._quad_cache) == 4
    assert keys_after_4[1] not in layer._quad_cache
    assert keys_after_4[0] in layer._quad_cache

    # Stream remaining matrices -> cache never exceeds max_cache_size.
    for q in qs[5:]:
        layer.forward(c, Q=q)
        assert len(layer._quad_cache) <= 4
    assert len(layer._quad_cache) == 4


# ---------------------------------------------------------------------------
# 5. equivariant.__all__ exports LorentzHyperbolicLayer & KoopmanVonNeumannLayer
# ---------------------------------------------------------------------------


def test_equivariant_all_exports_lorentz_and_koopman():
    """equivariant.__all__ includes LorentzHyperbolicLayer and KoopmanVonNeumannLayer."""
    assert "LorentzHyperbolicLayer" in equivariant.__all__
    assert "KoopmanVonNeumannLayer" in equivariant.__all__
    for symbol in equivariant.__all__:
        assert hasattr(equivariant, symbol), f"Missing exported symbol: {symbol}"
