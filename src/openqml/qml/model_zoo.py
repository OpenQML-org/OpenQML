"""Unified factory for retained genuine quantum-classical hybrid models in OpenQML."""

from __future__ import annotations

from typing import Any

from openqml.errors import ValidationError
from openqml.qml.qtda_topology import QuantumTopologicalFeatureExtractor

TopologicalFeatures = QuantumTopologicalFeatureExtractor

_MODEL_REGISTRY: dict[str, type] = {
    "tda": TopologicalFeatures,
    "topological": TopologicalFeatures,
    "qtda": TopologicalFeatures,
}


def list_models() -> tuple[str, ...]:
    """Return canonical model names available in `create_model`."""
    return ("topological",)


def create_model(name: str, **kwargs: Any) -> Any:
    """Instantiate a retained quantum-classical hybrid model by name."""
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("Model name must be a non-empty string.")
    key = name.strip().lower()
    cls = _MODEL_REGISTRY.get(key)
    if cls is None:
        raise ValidationError(
            f"Unknown model {name!r}. Available quantum-hybrid models: {list_models()}."
        )
    return cls(**kwargs)


__all__ = [
    "TopologicalFeatures",
    "create_model",
    "list_models",
]
