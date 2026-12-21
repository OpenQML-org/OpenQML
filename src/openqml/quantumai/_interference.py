"""Coherent readout for studies with a common measurement register."""

from collections.abc import Sequence

import numpy as np

from ..errors import ValidationError


def register_phases(inputs: Sequence[float], outcomes: int) -> np.ndarray:
    """Compose phase rotations on successive wires, keeping the entire input."""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValidationError("Supply a nonempty vector of finite phases.")
    return np.bincount(np.arange(values.size) % outcomes, weights=values, minlength=outcomes)


def interfere(phases, rates, *distributions):
    """Project an equal path superposition onto the coherent output port."""
    paths = [np.asarray(values, dtype=np.float64) for values in distributions]
    if not paths or any(path.ndim != 1 or not path.size for path in paths):
        raise ValidationError("Each path needs a nonempty vector of outcome weights.")
    rates = np.asarray(rates, dtype=np.float64)
    if rates.shape != (len(paths),) or not np.isfinite(rates).all():
        raise ValidationError("Each path requires one finite phase rate.")
    # Embed basis labels in the largest register. Shorter paths have zero
    # amplitude on the remaining labels. No sorting or postselection by rank.
    size = max(map(len, paths))
    angles = register_phases(phases, size)
    amplitudes = np.zeros(size, dtype=np.complex128)
    for weights, rate in zip(paths, rates, strict=True):
        if not np.isfinite(weights).all() or np.any(weights < -1e-12):
            raise ValidationError("Outcome weights must be finite and nonnegative.")
        weights = np.maximum(weights, 0.0)
        mass = weights.sum()
        if not np.isfinite(mass) or mass <= 0:
            raise ValidationError("A path has no finite probability mass.")
        amplitudes[: len(weights)] += np.sqrt(weights / mass) * np.exp(
            1j * rate * angles[: len(weights)]
        )
    norm = np.linalg.norm(amplitudes)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps * len(paths):
        raise ValidationError("The selected interference port has zero probability.")
    return amplitudes / norm
