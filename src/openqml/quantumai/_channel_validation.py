"""Validation shared by channel evolution, recovery and measurement."""

import numpy as np

from ..errors import ValidationError
from ..sim.qinfo_bottleneck import _to_complex_array, _validate_density_matrix


def _operators(items, name, dim, *, square):
    matrices = _to_complex_array(items, name)
    if (
        matrices.ndim != 3
        or not len(matrices)
        or matrices.shape[1] < 2
        or matrices.shape[2] != dim
        or (square and matrices.shape[1] != dim)
        or not np.isfinite(matrices).all()
    ):
        raise ValidationError(
            f"Expected a finite nonempty stack of {name} with input dimension {dim}."
        )
    return matrices


def _density(state, dim):
    value = _to_complex_array(state, "state")
    if value.shape == (dim,):
        norm = np.linalg.norm(value)
        if not np.isclose(norm, 1.0, atol=1e-10, rtol=0.0):
            raise ValidationError("Provide a normalized statevector.")
        return np.outer(value, value.conj()) / norm**2
    if value.shape != (dim, dim):
        raise ValidationError(f"Expected a vector or density matrix of dimension {dim}.")
    if dim == 1:
        if not np.allclose(value, [[1.0]], atol=1e-10, rtol=0):
            raise ValidationError("The trivial register has unit trace.")
        return np.ones((1, 1), dtype=np.complex128)
    return _validate_density_matrix(value)


def _check_identity(matrix, message):
    if not np.allclose(matrix, np.eye(matrix.shape[-1]), atol=1e-9, rtol=0):
        raise ValidationError(message)
