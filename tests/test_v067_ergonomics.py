"""Tests for v0.67.0 developer ergonomics, dtype parity, and actionable ValidationError messages."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit, Parameter
from openqml.ir.observables import PauliString
from openqml.qml.unified_hybrid import UnifiedHybridLayer


def _make_hybrid_layer() -> UnifiedHybridLayer:
    c = Circuit(2)
    c = c.ry(Parameter("x0"), 0).ry(Parameter("x1"), 1)
    c = c.cx(0, 1).ry(Parameter("w0"), 0).rz(Parameter("w1"), 1)
    obs = (PauliString("ZI"), PauliString("IZ"))
    return UnifiedHybridLayer(c, ["x0", "x1"], ["w0", "w1"], obs, seed=0)


def test_torch_dtype_parity_float32_and_float64() -> None:
    torch = pytest.importorskip("torch")
    layer = _make_hybrid_layer()
    for dtype in (torch.float32, torch.float64):
        mod = layer.to_torch_layer(dtype=dtype)
        x = torch.tensor([[0.2, -0.3], [0.5, 0.1]], dtype=dtype, requires_grad=True)
        y = mod(x)
        assert y.dtype == dtype
        assert y.shape == (2, 2)
        loss = (y ** 2).sum()
        loss.backward()
        assert x.grad is not None and x.grad.dtype == dtype
        assert mod.weights.grad is not None and mod.weights.grad.dtype == dtype


def test_unified_hybrid_validation_and_repr() -> None:
    layer = _make_hybrid_layer()
    r = repr(layer)
    assert "UnifiedHybridLayer(" in r
    assert "in_features=2" in r
    assert "out_features=2" in r
    assert "trainable_params=2" in r

    with pytest.raises(ValidationError, match="NaN or Inf"):
        layer.forward(np.array([[0.1, np.nan]]))

    with pytest.raises(ValidationError, match="Expected inputs shape"):
        layer.forward(np.array([[0.1, 0.2, 0.3]]))
