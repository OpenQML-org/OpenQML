"""Compatibility re-export of `openqml.qml.model_zoo` and `openqml.qml.models`."""

from openqml.qml.model_zoo import (
    TopologicalFeatures,
    create_model,
    list_models,
)
from openqml.qml.models import Model
from openqml.qml.models import _data as _data
from openqml.qml.models import _numpy_chunks as _numpy_chunks

__all__ = [
    "Model",
    "TopologicalFeatures",
    "create_model",
    "list_models",
]
