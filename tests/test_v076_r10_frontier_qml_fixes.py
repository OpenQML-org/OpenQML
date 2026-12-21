"""Regression tests for OpenQML v0.76.2 Round-10 Frontier QML Models fixes."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.qml.ebm import quantum_score_matching_loss
from openqml.qml.equivariant import KoopmanVonNeumannLayer, LorentzHyperbolicLayer
from openqml.qml.generative import MPSBornMachine, born_nll, shifted_tokens
from openqml.qml.graph_ops import QuantumGraphOperator, QuantumSpectralDiffusionLayer
from openqml.qml.kernels import (
    FidelityQuantumKernel,
    ProjectedQuantumKernel,
    QuantumGeometricKernelAligner,
    QuantumNeuralTangentKernel,
)
from openqml.qml.sequence import QuantumLinearAttentionPlan, build_torch_hamiltonian_ssm


def _make_reupload_circuit() -> tuple[Circuit, list[str], list[str]]:
    c = Circuit(2)
    x0, x1, w0, w1 = Parameter("x0"), Parameter("x1"), Parameter("w0"), Parameter("w1")
    c = c.ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1).cx(1, 0).ry(x0, 1).rz(x1, 0)
    return c, ["x0", "x1"], ["w0", "w1"]


# ---------------------------------------------------------------------------
# Fix 1: QuantumSpectralDiffusionLayer isolated nodes & empty-edge graph
# ---------------------------------------------------------------------------
class TestGraphOpsIsolatedAndLargeT:
    def test_isolated_nodes_zero_eigenvalue_and_unit_diagonal(self) -> None:
        adj_iso = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        qgo = QuantumGraphOperator(adj_iso)
        qsdl = QuantumSpectralDiffusionLayer(adj_iso, chebyshev_order=24)

        evals_qgo = qgo.spectrum.eigenvalues
        evals_qsdl = np.linalg.eigvalsh(qsdl.laplacian)
        assert np.allclose(evals_qsdl, evals_qgo, atol=1e-12)
        # Isolated nodes 2 and 3 have zero rows/cols in Laplacian -> eigenvalue 0
        assert qsdl.laplacian[2, 2] == 0.0
        assert qsdl.laplacian[3, 3] == 0.0
        assert qsdl.l_tilde[2, 2] == -1.0
        assert qsdl.l_tilde[3, 3] == -1.0

        feat = np.eye(4, dtype=np.float64)
        u_qgo = qgo.propagator(1.5)
        u_qsdl = qsdl.evolve_ctqw(feat, 1.5)
        assert np.allclose(u_qsdl, u_qgo, atol=1e-12)
        assert np.isclose(u_qsdl[2, 2], 1.0 + 0.0j, atol=1e-12)
        assert np.isclose(u_qsdl[3, 3], 1.0 + 0.0j, atol=1e-12)

    def test_empty_edge_graph_gives_identity(self) -> None:
        adj_empty = np.zeros((4, 4), dtype=np.float64)
        qsdl = QuantumSpectralDiffusionLayer(adj_empty, chebyshev_order=24)
        assert np.allclose(qsdl.laplacian, np.zeros((4, 4)))
        assert np.allclose(qsdl.l_tilde, -np.eye(4))
        u_empty = qsdl.evolve_ctqw(np.eye(4, dtype=np.float64), 1.7)
        assert np.allclose(u_empty, np.eye(4, dtype=np.complex128), atol=1e-12)

    # Fix 2: Large |t| unitarity preservation
    @pytest.mark.parametrize("t_val", [1.0, 20.0, 25.0, 35.0, -35.0])
    def test_large_t_chebyshev_unitarity_and_exact_match(self, t_val: float) -> None:
        adj_ring = np.array(
            [
                [0, 1, 0, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 0, 1, 0],
            ],
            dtype=np.float64,
        )
        qsdl = QuantumSpectralDiffusionLayer(adj_ring, chebyshev_order=24)
        qgo = QuantumGraphOperator(adj_ring)
        feat = np.eye(4, dtype=np.float64)

        u_exact = qgo.propagator(t_val)
        u_cheb = qsdl.evolve_ctqw(feat, t_val)
        assert float(np.max(np.abs(u_cheb - u_exact))) < 1e-12
        assert float(np.max(np.abs(np.linalg.norm(u_cheb, axis=0) - 1.0))) < 1e-12


# ---------------------------------------------------------------------------
# Fix 3: ProjectedQuantumKernel init_bandwidth > 0 & frozen bandwidth/gamma
# ---------------------------------------------------------------------------
class TestProjectedQuantumKernelFixes:
    @pytest.mark.parametrize("bad_bw", [0.0, -1.0, [-0.5, 1.0], [1.0, 0.0]])
    def test_init_rejects_nonpositive_bandwidth(self, bad_bw) -> None:
        c, f_params, w_params = _make_reupload_circuit()
        with pytest.raises(ValidationError):
            ProjectedQuantumKernel(c, f_params, w_params, init_bandwidth=bad_bw)

    def test_optimize_alignment_preserves_frozen_small_bandwidth_and_gamma(self) -> None:
        c, f_params, w_params = _make_reupload_circuit()
        rng = np.random.default_rng(42)
        X = rng.uniform(-1.0, 1.0, size=(6, 2))
        y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

        pqk = ProjectedQuantumKernel(c, f_params, w_params, init_bandwidth=1e-5, gamma=1e-5)
        res = pqk.optimize_alignment(
            X, y, steps=2, lr=0.05, train_bandwidth=False, train_gamma=False
        )
        assert np.allclose(res.bandwidth, np.array([1e-5, 1e-5]), rtol=0.0, atol=0.0)
        assert res.gamma == 1e-5
        assert np.allclose(pqk.bandwidth, np.array([1e-5, 1e-5]), rtol=0.0, atol=0.0)
        assert pqk.gamma == 1e-5


# ---------------------------------------------------------------------------
# Fix 4: FidelityQuantumKernel.optimize_alignment rejects backend='mps'
# ---------------------------------------------------------------------------
def test_fidelity_kernel_optimize_alignment_rejects_mps() -> None:
    c, f_params, w_params = _make_reupload_circuit()
    fqk_mps = FidelityQuantumKernel(c, f_params, w_params, backend="mps", max_bond_dimension=8)
    X = np.array([[0.1, 0.2], [0.3, -0.4], [-0.5, 0.6], [0.7, -0.8]])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    with pytest.raises(ValidationError, match="backend='dense'"):
        fqk_mps.optimize_alignment(X, y, steps=2, lr=0.08)


# ---------------------------------------------------------------------------
# Fix 5: QuantumNeuralTangentKernel input, qng_damping, and reg validation
# ---------------------------------------------------------------------------
class TestQuantumNeuralTangentKernelFixes:
    def _make_qntk(self) -> QuantumNeuralTangentKernel:
        c, f_params, w_params = _make_reupload_circuit()
        return QuantumNeuralTangentKernel(c, f_params, w_params, PauliString("ZZ"))

    def test_rejects_empty_and_bool_inputs(self) -> None:
        qntk = self._make_qntk()
        with pytest.raises(ValidationError):
            qntk.gram(np.zeros((0, 2)), weights=[0.3, -0.4], natural=True)
        with pytest.raises(ValidationError):
            qntk.gram(np.array([[True, False], [False, True]]), weights=[0.3, -0.4])
        with pytest.raises(ValidationError):
            qntk.gram(np.array([[0.1, 0.2]]), weights=[True, False])

    @pytest.mark.parametrize("bad_val", [0.0, -1.0, float("nan"), float("inf"), True, False])
    def test_gram_and_lazy_predict_reject_invalid_damping_and_reg(self, bad_val) -> None:
        qntk = self._make_qntk()
        X = np.array([[0.1, 0.2], [0.3, -0.4], [-0.5, 0.6]])
        y = np.array([1.0, -1.0, 0.5])
        with pytest.raises(ValidationError):
            qntk.gram(X, weights=[0.3, -0.4], natural=True, qng_damping=bad_val)
        with pytest.raises(ValidationError):
            qntk.lazy_predict(X, y, X[:1], weights=[0.3, -0.4], reg=bad_val)
        with pytest.raises(ValidationError):
            qntk.lazy_predict(X, y, X[:1], weights=[0.3, -0.4], natural=True, qng_damping=bad_val)


# ---------------------------------------------------------------------------
# Fix 6: sequence.py (build_torch_hamiltonian_ssm & QuantumLinearAttentionPlan)
# ---------------------------------------------------------------------------
class TestSequenceFixes:
    @pytest.mark.parametrize("bad_dim", [0, -1, True, 1.5])
    def test_build_torch_ssm_validates_dims(self, bad_dim) -> None:
        with pytest.raises(ValidationError):
            build_torch_hamiltonian_ssm(bad_dim, 4)
        with pytest.raises(ValidationError):
            build_torch_hamiltonian_ssm(4, bad_dim)

    @pytest.mark.parametrize("bad_floor", [0.0, -2.0, float("nan"), float("inf"), True])
    def test_build_torch_ssm_validates_damping_floor(self, bad_floor) -> None:
        with pytest.raises(ValidationError):
            build_torch_hamiltonian_ssm(4, 6, damping_floor=bad_floor)

    def test_torch_ssm_handles_zero_seq_len(self) -> None:
        torch = pytest.importorskip("torch")
        ssm = build_torch_hamiltonian_ssm(4, 6, damping_floor=1e-4).double()
        y_batched = ssm(torch.zeros(2, 0, 4, dtype=torch.float64))
        assert tuple(y_batched.shape) == (2, 0, 4)
        y_unbatched = ssm(torch.zeros(0, 4, dtype=torch.float64))
        assert tuple(y_unbatched.shape) == (0, 4)

    @pytest.mark.parametrize("feature_map", ["bloch_exp", "born"])
    def test_qla_rejects_zero_feature_width(self, feature_map: str) -> None:
        qla = QuantumLinearAttentionPlan(feature_map=feature_map)
        with pytest.raises(ValidationError):
            qla.forward(np.zeros((2, 3, 0)), np.zeros((2, 3, 0)), np.zeros((2, 3, 2)))
        with pytest.raises(ValidationError):
            qla.forward(np.zeros((2, 3, 2)), np.zeros((2, 3, 2)), np.zeros((2, 3, 0)))


# ---------------------------------------------------------------------------
# Fix 7: generative.py (born_nll, shifted_tokens mask validation; MPSBornMachine.fit)
# ---------------------------------------------------------------------------
class TestGenerativeFixes:
    def test_born_nll_and_shifted_tokens_reject_float_and_nonbinary_masks_numpy(self) -> None:
        p = np.array([[0.7, 0.3], [0.4, 0.6]], dtype=np.float64)
        y = np.array([0, 1], dtype=np.int64)
        with pytest.raises(ValidationError):
            born_nll(p, y, backend="numpy", mask=np.array([0.5, 2.0]))
        with pytest.raises(ValidationError):
            born_nll(p, y, backend="numpy", mask=np.array([0, 2], dtype=np.int64))

        ids = np.array([[0, 1], [1, 0]], dtype=np.int64)
        with pytest.raises(ValidationError):
            shifted_tokens(ids, 2, backend="numpy", mask=np.array([[0.5, 1.0], [0.0, 1.0]]))
        with pytest.raises(ValidationError):
            shifted_tokens(ids, 2, backend="numpy", reset_mask=np.array([[0, 2], [0, 1]]))

    def test_born_nll_and_shifted_tokens_reject_float_and_nonbinary_masks_torch(self) -> None:
        torch = pytest.importorskip("torch")
        p_t = torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=torch.float64)
        y_t = torch.tensor([0, 1], dtype=torch.int64)
        with pytest.raises(ValidationError):
            born_nll(p_t, y_t, backend="torch", mask=torch.tensor([0.5, 2.0]))
        with pytest.raises(ValidationError):
            born_nll(p_t, y_t, backend="torch", mask=torch.tensor([0, 2], dtype=torch.int64))
        # Valid 0/1 integer mask and bool mask still work
        loss_int = born_nll(p_t, y_t, backend="torch", mask=torch.tensor([1, 0], dtype=torch.int64))
        loss_bool = born_nll(p_t, y_t, backend="torch", mask=torch.tensor([True, False]))
        assert torch.allclose(loss_int, loss_bool)

        ids_t = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
        with pytest.raises(ValidationError):
            shifted_tokens(ids_t, 2, backend="torch", mask=torch.tensor([[0.5, 1.0], [0.0, 1.0]]))
        with pytest.raises(ValidationError):
            shifted_tokens(
                ids_t,
                2,
                backend="torch",
                reset_mask=torch.tensor([[0, -1], [0, 1]], dtype=torch.int64),
            )

    def test_born_nll_and_shifted_tokens_reject_float_and_nonbinary_masks_jax(self) -> None:
        pytest.importorskip("jax")
        import jax.numpy as jnp

        p_j = jnp.array([[0.7, 0.3], [0.4, 0.6]], dtype=jnp.float32)
        y_j = jnp.array([0, 1], dtype=jnp.int32)
        with pytest.raises(ValidationError):
            born_nll(p_j, y_j, backend="jax", mask=jnp.array([0.5, 2.0]))
        with pytest.raises(ValidationError):
            born_nll(p_j, y_j, backend="jax", mask=jnp.array([0, 2], dtype=jnp.int32))
        loss_int = born_nll(p_j, y_j, backend="jax", mask=jnp.array([1, 0], dtype=jnp.int32))
        loss_bool = born_nll(p_j, y_j, backend="jax", mask=jnp.array([True, False]))
        assert np.allclose(np.asarray(loss_int), np.asarray(loss_bool))

        ids_j = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
        with pytest.raises(ValidationError):
            shifted_tokens(ids_j, 2, backend="jax", mask=jnp.array([[0.5, 1.0], [0.0, 1.0]]))

    def test_mps_born_machine_fit_rejects_bool_and_float_arrays(self) -> None:
        mps = MPSBornMachine(num_qubits=3, bond_dim=2, max_bond_dim=4, seed=0)
        bool_x = np.array([[True, False, True], [False, True, False]])
        float_x = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        with pytest.raises(ValidationError):
            mps.fit(bool_x, epochs=1, lr=0.08)
        with pytest.raises(ValidationError):
            mps.fit(float_x, epochs=1, lr=0.08)
        # Integer 0/1 still succeeds
        res = mps.fit(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int64), epochs=1, lr=0.08)
        assert np.isfinite(res.final_nll)


# ---------------------------------------------------------------------------
# Fix 8: ebm.py (quantum_score_matching_loss) & equivariant.py (Lorentz & KvN)
# ---------------------------------------------------------------------------
class TestEbmAndEquivariantFixes:
    def test_dsm_torch_validation(self) -> None:
        torch = pytest.importorskip("torch")

        def e_fn(z):
            return 0.5 * torch.sum(z * z, dim=-1)

        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, torch.empty((0, 3)), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, torch.empty((2, 0)), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, torch.tensor([[float("nan"), 1.0]]), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, torch.tensor([[float("inf"), 1.0]]), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, torch.tensor([[1, 2]], dtype=torch.int64), sigma=0.2)

    def test_dsm_jax_validation(self) -> None:
        pytest.importorskip("jax")
        import jax.numpy as jnp

        def e_fn(z):
            return 0.5 * jnp.sum(z * z, axis=-1)

        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, jnp.empty((0, 3), dtype=jnp.float32), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, jnp.empty((2, 0), dtype=jnp.float32), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, jnp.array([[jnp.nan, 1.0]]), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, jnp.array([[jnp.inf, 1.0]]), sigma=0.2)
        with pytest.raises(ValidationError):
            quantum_score_matching_loss(e_fn, jnp.array([[1, 2]], dtype=jnp.int32), sigma=0.2)

    @pytest.mark.parametrize(
        "bad_curv", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "1.0"]
    )
    def test_lorentz_hyperbolic_layer_rejects_invalid_curvature(self, bad_curv) -> None:
        with pytest.raises(ValidationError):
            LorentzHyperbolicLayer(curvature=bad_curv)

    def test_kvn_fit_rejects_empty_dataset(self) -> None:
        kvn = KoopmanVonNeumannLayer(input_dim=2, hilbert_dim=4)
        with pytest.raises(ValidationError):
            kvn.fit(np.zeros((0, 2)), np.zeros((0, 2)))


# ---------------------------------------------------------------------------
# Fix 9: QuantumGeometricKernelAligner.predict 1D / empty / feature-mismatch & extreme CV R^2
# ---------------------------------------------------------------------------
class TestQuantumGeometricKernelAlignerFixes:
    def test_predict_validates_shape(self) -> None:
        x0, x1 = Parameter("x0"), Parameter("x1")
        c = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1)
        rng = np.random.default_rng(42)
        X = rng.uniform(-1.0, 1.0, size=(6, 2))
        y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

        aligner = QuantumGeometricKernelAligner(
            c, ["x0", "x1"], gamma_grid=(0.5,), ridge_grid=(1e-2,)
        )
        aligner.fit(X, y)

        with pytest.raises(ValidationError):
            aligner.predict(X[0])  # 1D input
        with pytest.raises(ValidationError):
            aligner.predict(np.zeros((0, 2)))  # empty batch
        with pytest.raises(ValidationError):
            aligner.predict(np.zeros((2, 3)))  # wrong feature width

        preds = aligner.predict(X[:2])
        assert preds.shape == (2,)
        assert np.all(np.isfinite(preds))

    def test_fit_handles_extreme_negative_cv_r2(self) -> None:
        x0, x1 = Parameter("x0"), Parameter("x1")
        c = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1)
        X_col = np.array(
            [
                [0.0, 0.0],
                [1e-3, 0.0],
                [2e-3, 0.0],
                [3e-3, 0.0],
                [0.0, 1e-3],
                [1e-3, 1e-3],
                [2e-3, 1e-3],
                [3e-3, 1e-3],
            ]
        )
        y_col = np.array([0.0, 1e6, 0.0, 1e6, 1e6, 0.0, 1e6, 0.0])
        aligner = QuantumGeometricKernelAligner(
            c, ["x0", "x1"], gamma_grid=(1.0,), ridge_grid=(1e-12,)
        )
        report = aligner.fit(X_col, y_col)
        assert np.isfinite(report.geometric_difference)


def test_koopman_generator_reconstructs_degenerate_unitary():
    from scipy.linalg import expm

    from openqml.qml.equivariant import KoopmanVonNeumannLayer

    rng = np.random.default_rng(0)
    x0 = rng.normal(size=(4, 2))
    x1 = rng.normal(size=(4, 2))
    layer = KoopmanVonNeumannLayer(input_dim=2, hilbert_dim=16, dt=0.5, unitary=True, seed=0)
    layer.fit(np.vstack([x0, x1]), np.vstack([x1, x0]))
    np.testing.assert_allclose(
        expm(-1j * layer.generator_ * layer.dt), layer.propagator_, atol=1e-10
    )


def test_mps_born_machine_trains_at_80_qubits():
    from openqml.qml.generative import MPSBornMachine

    mps = MPSBornMachine(num_qubits=80, bond_dim=4, max_bond_dim=8, seed=0)
    samples = np.zeros((16, 80), dtype=np.int64)
    nll_before = -float(np.mean(mps.log_prob(samples)))
    res = mps.fit(samples, epochs=3, lr=0.1)
    assert res.final_nll < nll_before - 1.0


def test_mps_born_machine_tiny_psi_gradient_clipping_no_overflow():
    from openqml.qml.generative import MPSBornMachine

    mps = MPSBornMachine(num_qubits=2, max_bond_dim=2, seed=0)
    c0 = np.zeros((1, 2, 1), dtype=np.float64)
    c0[0, 0, 0], c0[0, 1, 0] = 1.0, 1e-100
    c1 = np.zeros((1, 2, 1), dtype=np.float64)
    c1[0, 0, 0], c1[0, 1, 0] = 1.0, 1e-100
    mps.cores = [c0, c1]
    x = np.array([[1, 1], [0, 0]], dtype=np.int64)
    nll0 = mps.nll(x)
    res = mps.fit(x, epochs=5, lr=0.1)
    assert np.isfinite(res.final_nll) and res.final_nll < nll0 - 1.0
