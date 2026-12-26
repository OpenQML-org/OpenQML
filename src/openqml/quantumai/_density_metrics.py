"""Stable Uhlmann fidelity and Bures distance for dense positive operators."""

import numpy as np
from scipy.linalg import svd, svdvals

from ..errors import ValidationError


def _factor(matrix):
    # The root factor need not itself be Hermitian: A @ A† is the state.
    values, vectors = np.linalg.eigh(0.5 * matrix + 0.5 * matrix.conj().T)
    tolerance = 16 * len(matrix) * np.finfo(float).eps * np.max(np.abs(values))
    if values[0] < -tolerance:
        raise ValidationError("Bures metrics require positive semidefinite matrices.")
    return vectors * np.sqrt(np.maximum(values, 0.0))


def _factors(rho, sigma):
    left, right = (np.asarray(state, dtype=np.complex128) for state in (rho, sigma))
    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.shape[0] != left.shape[1]
        or not len(left)
    ):
        raise ValidationError("Supply two nonempty square matrices of the same shape.")
    for state in (left, right):
        if not np.isfinite(state).all():
            raise ValidationError("Density matrices must be finite.")
        tolerance = 16 * len(state) * np.finfo(float).eps * np.max(np.abs(state))
        if np.max(np.abs(state - state.conj().T)) > tolerance:
            raise ValidationError("Density matrices must be Hermitian.")
    a = _factor(left)
    same = np.array_equal(left, right)
    return a, a if same else _factor(right), same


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
    u, _, vh = svd(a.conj().T @ b)
    difference = a - b @ (vh.conj().T @ u.conj().T)
    return float(np.vdot(difference, difference).real)


def bures_distance(rho, sigma):
    return float(np.sqrt(bures_wasserstein_squared(rho, sigma)))
