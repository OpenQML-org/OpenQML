"""Regression tests for Round-5 QML architecture fixes (v0.76.2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openqml.errors import ValidationError
from openqml.qml import activations, graph_ops, models
from openqml.qml._attention import QuantumNystromSpectralAttention
from openqml.qml.graph_ops import (
    QuantumGraphOperator,
    QuantumSpectralDiffusionLayer,
    build_torch_quantum_graph_conv,
)


# ---------------------------------------------------------------------------
# 1. QuantumGraphOperator.from_correlation(..., method="power")
# ---------------------------------------------------------------------------
class TestFromCorrelationPower:
    def test_zero_off_diagonal_maps_to_zero_for_positive_beta(self):
        corr = np.eye(4, dtype=np.float64)
        op = QuantumGraphOperator.from_correlation(corr, method="power", beta=1.0, threshold=0.0)
        assert np.allclose(op._adj, 0.0)

    def test_mixed_zero_and_nonzero_correlations(self):
        corr = np.array(
            [
                [1.0, 0.0, -0.5],
                [0.0, 1.0, 0.25],
                [-0.5, 0.25, 1.0],
            ],
            dtype=np.float64,
        )
        op = QuantumGraphOperator.from_correlation(corr, method="power", beta=2.0, threshold=0.0)
        expected = np.array(
            [
                [0.0, 0.0, 0.25],
                [0.0, 0.0, 0.0625],
                [0.25, 0.0625, 0.0],
            ],
            dtype=np.float64,
        )
        assert np.allclose(op._adj, expected)

    def test_beta_zero_maps_masked_entries_to_one(self):
        corr = np.array(
            [
                [1.0, 0.0, 0.4],
                [0.0, 1.0, 0.1],
                [0.4, 0.1, 1.0],
            ],
            dtype=np.float64,
        )
        op = QuantumGraphOperator.from_correlation(corr, method="power", beta=0.0, threshold=0.2)
        expected = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        assert np.allclose(op._adj, expected)

    def test_negative_beta_rejects_zero_above_threshold(self):
        corr = np.eye(3, dtype=np.float64)
        with pytest.raises(ValidationError):
            QuantumGraphOperator.from_correlation(corr, method="power", beta=-1.0, threshold=0.0)

    def test_negative_beta_strictly_positive_above_threshold(self):
        corr = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64)
        op = QuantumGraphOperator.from_correlation(corr, method="power", beta=-1.0, threshold=0.1)
        expected = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
        assert np.allclose(op._adj, expected)


# ---------------------------------------------------------------------------
# 2. QuantumNystromSpectralAttention
# ---------------------------------------------------------------------------
class TestQuantumNystromSpectralAttention:
    @pytest.mark.parametrize("bad_landmarks", [0, 1, -4, 2.9, True, False, "4"])
    def test_init_invalid_num_landmarks(self, bad_landmarks):
        with pytest.raises(ValidationError):
            QuantumNystromSpectralAttention(num_landmarks=bad_landmarks)

    @pytest.mark.parametrize("bad_rcond", [-1e-3, float("nan"), float("inf"), True, "1e-6"])
    def test_init_invalid_rcond(self, bad_rcond):
        with pytest.raises(ValidationError):
            QuantumNystromSpectralAttention(num_landmarks=4, rcond=bad_rcond)

    def test_bounded_output_no_blowup_on_standard_normal(self):
        rng = np.random.default_rng(42)
        attn = QuantumNystromSpectralAttention(num_landmarks=4)
        q = rng.normal(size=(16, 8))
        k = rng.normal(size=(16, 8))
        v = rng.normal(size=(16, 8))
        out = attn.forward(q, k, v)
        assert out.shape == (16, 8)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) < 1e3

    def test_exact_parity_when_m_equals_seq_len(self):
        rng = np.random.default_rng(7)
        q = rng.normal(size=(12, 6))
        k = rng.normal(size=(12, 6))
        v = rng.normal(size=(12, 5))
        attn = QuantumNystromSpectralAttention(num_landmarks=12, rcond=1e-12)
        assert np.allclose(attn.forward(q, k, v), attn.forward_exact(q, k, v), atol=1e-11)

    @pytest.mark.parametrize(
        "l_q,l_k,d,dv", [(10, 6, 8, 8), (5, 12, 8, 4), (1, 7, 4, 3), (7, 1, 4, 3)]
    )
    def test_cross_attention_shapes_and_finiteness(self, l_q, l_k, d, dv):
        rng = np.random.default_rng(123)
        q = rng.normal(size=(l_q, d))
        k = rng.normal(size=(l_k, d))
        v = rng.normal(size=(l_k, dv))
        attn = QuantumNystromSpectralAttention(num_landmarks=4)
        out = attn.forward(q, k, v)
        out_exact = attn.forward_exact(q, k, v)
        assert out.shape == (l_q, dv)
        assert out_exact.shape == (l_q, dv)
        assert np.all(np.isfinite(out))
        assert np.all(np.isfinite(out_exact))

    @pytest.mark.parametrize(
        "q,k,v",
        [
            (np.zeros((0, 4)), np.zeros((0, 4)), np.zeros((0, 4))),
            (np.zeros((4, 0)), np.zeros((4, 0)), np.zeros((4, 4))),
            (np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 0))),
            (np.zeros((2, 4, 4)), np.zeros((2, 4, 4)), np.zeros((2, 4, 4))),
            (np.zeros((4,)), np.zeros((4,)), np.zeros((4,))),
            (np.full((4, 4), np.nan), np.ones((4, 4)), np.ones((4, 4))),
            (np.ones((4, 4)), np.full((4, 4), np.inf), np.ones((4, 4))),
            (np.ones((4, 4), dtype=bool), np.ones((4, 4)), np.ones((4, 4))),
            (np.ones((4, 4), dtype=np.complex128), np.ones((4, 4)), np.ones((4, 4))),
            (np.ones((4, 3)), np.ones((4, 5)), np.ones((4, 4))),
            (np.ones((4, 4)), np.ones((6, 4)), np.ones((5, 4))),
        ],
    )
    def test_forward_and_forward_exact_validation(self, q, k, v):
        attn = QuantumNystromSpectralAttention(num_landmarks=4)
        with pytest.raises(ValidationError):
            attn.forward(q, k, v)
        with pytest.raises(ValidationError):
            attn.forward_exact(q, k, v)


# ---------------------------------------------------------------------------
# 3. QuantumSpectralDiffusionLayer
# ---------------------------------------------------------------------------
class TestQuantumSpectralDiffusionLayer:
    def test_exported_in_all(self):
        assert "QuantumSpectralDiffusionLayer" in graph_ops.__all__

    def test_init_validation(self):
        signed = np.array([[0.0, 2.0, -1.5], [2.0, 0.0, 2.0], [-1.5, 2.0, 0.0]])
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(signed)
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(np.array([[0.0, np.nan], [np.nan, 0.0]]))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(np.array([[False, True], [True, False]]))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(np.ones((1, 1)))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(np.ones((2, 3)))

        path = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        for bad_order in (-1, 2.5, True):
            with pytest.raises(ValidationError):
                QuantumSpectralDiffusionLayer(path, chebyshev_order=bad_order)

        # Zero order is valid
        sdl0 = QuantumSpectralDiffusionLayer(path, chebyshev_order=0)
        assert sdl0.chebyshev_order == 0
        out0 = sdl0.evolve_ctqw(np.array([1.0, 0.0, 0.0]), 0.0)
        assert np.allclose(out0, np.array([1.0, 0.0, 0.0]))

    def test_evolve_ctqw_validation(self):
        path = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        sdl = QuantumSpectralDiffusionLayer(path, chebyshev_order=16)
        x1d = np.array([1.0, 0.0, 0.0])

        for bad_t in (float("nan"), float("inf"), True, "1.0"):
            with pytest.raises(ValidationError):
                sdl.evolve_ctqw(x1d, bad_t)

        for bad_x in (
            np.ones((3, 2, 2)),
            np.array([np.nan, 0.0, 0.0]),
            np.array([True, False, True]),
            np.ones((4, 2)),
            np.ones((3, 0)),
        ):
            with pytest.raises(ValidationError):
                sdl.evolve_ctqw(bad_x, 1.0)

    def test_multiscale_interference_features_1d_and_2d_shapes(self):
        path = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        sdl = QuantumSpectralDiffusionLayer(path, chebyshev_order=20)

        x1d = np.array([1.0, 0.0, 0.0])
        feat1d = sdl.multiscale_interference_features(x1d, (0.5, 1.5))
        assert feat1d.shape == (3, 4)
        assert np.all(np.isfinite(feat1d))

        x2d = np.ones((3, 2))
        feat2d = sdl.multiscale_interference_features(x2d, (0.5, 1.5, 3.0))
        assert feat2d.shape == (3, 12)

        with pytest.raises(ValidationError):
            sdl.multiscale_interference_features(x2d, ())
        with pytest.raises(ValidationError):
            sdl.multiscale_interference_features(x2d, (float("nan"),))


# ---------------------------------------------------------------------------
# 4. _TorchHybridRMSNorm & _TorchHybridSwiGLU
# ---------------------------------------------------------------------------
class TestTorchActivationsParityAndFiniteness:
    def test_torch_rmsnorm_large_float32_matches_numpy_with_finite_grad(self):
        rn = activations.QuantumRMSNorm(4)
        rn_t = rn.to_torch(dtype=torch.float32)

        x_np = np.full((2, 4), 1e20, dtype=np.float32)
        y_np = rn(x_np)

        x_t = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        y_t = rn_t(x_t)
        assert torch.isfinite(y_t).all()
        assert np.allclose(y_t.detach().numpy(), y_np, atol=1e-5)

        y_t.sum().backward()
        assert x_t.grad is not None and torch.isfinite(x_t.grad).all()
        assert rn_t.gamma.grad is not None and torch.isfinite(rn_t.gamma.grad).all()

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_torch_rmsnorm_and_swiglu_reject_nonfinite(self, bad_val):
        rn_t = activations.QuantumRMSNorm(4).to_torch(dtype=torch.float32)
        sg_t = activations.QuantumSwiGLU(4, 8, 4).to_torch(dtype=torch.float32)
        x_bad = torch.tensor([[bad_val, 1.0, 2.0, 3.0]], dtype=torch.float32)

        with pytest.raises(ValidationError):
            rn_t(x_bad)
        with pytest.raises(ValidationError):
            sg_t(x_bad)


# ---------------------------------------------------------------------------
# 5. build_torch_quantum_graph_conv
# ---------------------------------------------------------------------------
class TestBuildTorchQuantumGraphConv:
    def test_builder_validation(self):
        op = QuantumGraphOperator(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float))

        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv("not_an_op", 4, 4)
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, 0, 4)
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, 4, -1)
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, True, 4)
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, 4, 4, init_times=())
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, 4, 4, init_times=(float("nan"),))
        with pytest.raises(ValidationError):
            build_torch_quantum_graph_conv(op, 4, 4, init_times=(float("inf"),))

    def test_forward_validation_and_valid_execution(self):
        op = QuantumGraphOperator(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float))
        layer = build_torch_quantum_graph_conv(op, 4, 2, init_times=(0.5, 1.5))

        for bad_x in (
            np.ones((3, 4)),
            torch.ones((3, 4), dtype=torch.bool),
            torch.ones((3, 4), dtype=torch.int64),
            torch.randn(3),
            torch.randn(1, 1, 3, 4),
            torch.randn(2, 4),
            torch.randn(3, 5),
            torch.randn(0, 3, 4),
            torch.tensor([[float("nan"), 0.0, 0.0, 0.0]] * 3),
        ):
            with pytest.raises(ValidationError):
                layer(bad_x)

        x2d = torch.randn(3, 4, requires_grad=True)
        y2d = layer(x2d)
        assert y2d.shape == (3, 2)
        assert torch.isfinite(y2d).all()
        y2d.sum().backward()
        assert x2d.grad is not None and torch.isfinite(x2d.grad).all()

        x3d = torch.randn(2, 3, 4)
        y3d = layer(x3d)
        assert y3d.shape == (2, 3, 2)
        assert torch.isfinite(y3d).all()


# ---------------------------------------------------------------------------
# 6. Model._data & target validation bool rejection
# ---------------------------------------------------------------------------
class TestModelBoolRejection:
    def test_model_rejects_numpy_bool_inputs_and_targets(self):
        m = models.Model(
            4, 2, task="regression", framework="torch", hidden_features=8, depth=1, num_qubits=2
        )
        x_bool = np.array([[True, False, True, False]] * 4, dtype=bool)
        y_bool = np.array([[True, False]] * 4, dtype=bool)
        x_float = np.ones((4, 4), dtype=np.float32)
        y_float = np.ones((4, 2), dtype=np.float32)

        with pytest.raises(ValidationError):
            m.fit(x_bool, y_float, epochs=1, batch_size=2)
        with pytest.raises(ValidationError):
            m.fit(x_float, y_bool, epochs=1, batch_size=2)

        m.fit(x_float, y_float, epochs=1, batch_size=2)
        with pytest.raises(ValidationError):
            m.predict(x_bool)

    def test_model_rejects_torch_bool_tensors(self):
        m = models.Model(
            4, 2, task="classification", framework="torch", hidden_features=8, depth=1, num_qubits=2
        )
        x_bool = torch.ones((4, 4), dtype=torch.bool)
        y_bool = torch.tensor([True, False, True, False], dtype=torch.bool)
        x_float = torch.ones((4, 4), dtype=torch.float32)
        y_int = torch.tensor([0, 1, 0, 1], dtype=torch.int64)

        with pytest.raises(ValidationError):
            m.fit(x_bool, y_int, epochs=1, batch_size=2)
        with pytest.raises(ValidationError):
            m.fit(x_float, y_bool, epochs=1, batch_size=2)

        # Direct _check_targets guard for bool classification labels
        with pytest.raises(ValidationError):
            m._check_targets(np.ones((4, 4)), np.array([True, False, True, False]), 2, features=4)
        with pytest.raises(ValidationError):
            m._check_targets(x_float, y_bool, 2, features=4)


def test_nystrom_attention_row_sum_conservation_under_truncation():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(8, 4)) * 3.0
    k = rng.normal(size=(8, 4)) * 3.0
    out = QuantumNystromSpectralAttention(num_landmarks=4, rcond=0.2).forward(q, k, np.eye(8))
    np.testing.assert_allclose(out.sum(axis=-1), np.ones(8), atol=1e-12)


def test_hybrid_swiglu_preserves_quadratic_scaling_above_1e70():
    from openqml.qml.activations import HybridSwiGLU

    layer = HybridSwiGLU(
        in_features=4, hidden_features=4, out_features=4, quantum_modulation=0.0, seed=42
    )
    y1 = layer.forward(np.array([[1e70, -1e70, 0.5e70, -0.5e70]]))
    y2 = layer.forward(np.array([[1e71, -1e71, 0.5e71, -0.5e71]]))
    np.testing.assert_allclose(y2 / y1, 100.0, rtol=1e-6)


def test_hybrid_swiglu_finite_at_extreme_1e308_input():
    from openqml.qml.activations import HybridSwiGLU

    layer = HybridSwiGLU(in_features=16, hidden_features=16, seed=0)
    out = layer.forward(np.full((2, 16), 1e308, dtype=np.float64))
    assert out.shape == (2, 16) and np.all(np.isfinite(out))
