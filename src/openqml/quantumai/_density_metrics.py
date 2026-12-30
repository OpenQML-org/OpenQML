"""Stable Uhlmann fidelity and Bures distance for dense positive operators."""

import numpy as np
from scipy.linalg import svd, svdvals

from ..errors import ValidationError


def _hermitian(matrix, label):
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValidationError(f"{label} must be a nonempty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValidationError(f"{label} must be finite.")
    tolerance = 16 * len(matrix) * np.finfo(float).eps * np.max(np.abs(matrix))
    if np.max(np.abs(matrix - matrix.conj().T)) > tolerance:
        raise ValidationError(f"{label} must be Hermitian.")
    return 0.5 * matrix + 0.5 * matrix.conj().T


def _psd_eigh(matrix):
    matrix = _hermitian(matrix, "Density matrix")
    values, vectors = np.linalg.eigh(matrix)
    tolerance = 16 * len(matrix) * np.finfo(float).eps * np.max(np.abs(values))
    if values[0] < -tolerance:
        raise ValidationError("Bures metrics require positive semidefinite matrices.")
    return np.maximum(values, 0.0), vectors


def _factor(matrix):
    # The root factor need not itself be Hermitian: A @ A† is the state.
    values, vectors = _psd_eigh(matrix)
    return vectors * np.sqrt(values)


def _factors(rho, sigma):
    left, right = (np.asarray(state, dtype=np.complex128) for state in (rho, sigma))
    if left.shape != right.shape:
        raise ValidationError("Supply two nonempty square matrices of the same shape.")
    a = _factor(left)
    same = np.array_equal(left, right)
    return a, a if same else _factor(right), same


def _align_factors(a, b):
    # Align the purification factors by a unitary polar/Procrustes factor,
    # even when one or both density matrices have a null space.
    u, _, vh = svd(a.conj().T @ b)
    return b @ (vh.conj().T @ u.conj().T)


def _sld_components(rho, tangents, *, regularization=0.0, cutoff=0.0):
    values, vectors = _psd_eigh(rho)
    derivatives = np.asarray(tangents, dtype=np.complex128)
    d = len(values)
    if derivatives.ndim != 3 or derivatives.shape[1:] != (d, d):
        raise ValidationError(
            "Density tangents must have shape (parameters, dimension, dimension)."
        )
    if not np.isfinite(regularization) or regularization < 0:
        raise ValidationError("regularization must be finite and nonnegative.")
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValidationError("cutoff must be finite and nonnegative.")
    for tangent in derivatives:
        _hermitian(tangent, "Density tangent")
    derivatives = 0.5 * derivatives + 0.5 * derivatives.swapaxes(-1, -2).conj()
    transformed = vectors.conj().T @ derivatives @ vectors
    values = values + regularization
    denom = values[:, None] + values[None, :]
    # A nonzero exact null-null tangent has no finite symmetric logarithmic
    # derivative. Only ignore residuals consistent with basis-change roundoff.
    null = denom == 0
    if cutoff == 0 and np.any(null) and len(derivatives):
        scale = np.max(np.abs(derivatives), axis=(1, 2))
        tol = 16 * d * np.finfo(float).eps * scale
        if np.any(np.abs(transformed[:, null]) > tol[:, None]):
            raise ValidationError(
                "Density tangent has a nonzero null-space block; SLD is singular."
            )
    active = denom > cutoff
    safe = np.where(active, denom, 1.0)
    scaled = np.where(active, transformed / np.sqrt(safe), 0.0)
    # Weighted SLDs avoid forming 2*d_rho/(lambda_i+lambda_j), which can
    # overflow long before the metric itself is too large to represent.
    weighted = scaled * (2.0 * np.sqrt(values[:, None] / safe))
    return scaled, weighted


def uhlmann_fidelity(rho, sigma):
    """Squared Uhlmann fidelity of normalized density matrices."""
    a, b, same = _factors(rho, sigma)
    overlap = np.vdot(a, a).real if same else svdvals(a.conj().T @ b).sum()
    return float(np.clip(overlap, 0, 1) ** 2)


def bures_wasserstein_squared(rho, sigma):
    """Squared Bures–Wasserstein distance, also for unnormalized PSD operators."""
    a, b, same = _factors(rho, sigma)
    if same:
        return 0.0
    # Orthogonal Procrustes avoids subtracting nearly equal traces. Singular
    # values of the overlap avoid squaring its condition number.
    difference = a - _align_factors(a, b)
    return float(np.vdot(difference, difference).real)


def bures_distance(rho, sigma):
    return float(np.sqrt(bures_wasserstein_squared(rho, sigma)))
