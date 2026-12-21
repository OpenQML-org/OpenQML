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
    probs = np.stack(distributions)
    rates = np.asarray(rates, dtype=np.float64)
    if rates.shape != (len(probs),) or not np.isfinite(rates).all():
        raise ValidationError("Each path requires one finite phase rate.")
    if probs.shape[1:] != phases.shape or not np.isfinite(probs).all() or np.any(probs < -1e-12):
        raise ValidationError("The paths must share one measurement register.")
    mass = probs.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValidationError("A path has no probability mass.")
    paths = np.sqrt(np.maximum(probs, 0) / mass) * np.exp(1j * rates[:, None] * phases)
    amplitudes = paths.sum(axis=0)
    norm = np.linalg.norm(amplitudes)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps * len(paths):
        raise ValidationError("The selected interference port has zero probability.")
    return amplitudes / norm
