"""Dimension-parametric traceless Hermitian bases and deterministic token coordinates."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from ..ir.core import integer
from ._state_workspace import require_bytes


def lie_workspace(dim: int, budget: int, *, copies: int = 8) -> int:
    """Charge the dense Lie basis and factorization work before materialization."""
    dim = integer(dim, "Hilbert dimension", 2)
    require_bytes(
        copies * 16 * dim**2 * (dim**2 - 1) + 256 * dim**2,
        budget,
        "Dense Lie workspace",
    )
    return dim


def hermitian_basis(dim: int, *, normalized: bool = True) -> np.ndarray:
    """Generalized Gell-Mann basis, ordered by off-diagonals then diagonals."""
    basis = np.zeros((dim**2 - 1, dim, dim), dtype=np.complex128)
    index = 0
    for j in range(dim):
        for k in range(j + 1, dim):
            basis[index, j, k] = basis[index, k, j] = 1.0
            basis[index + 1, j, k] = -1j
            basis[index + 1, k, j] = 1j
            index += 2
    for m in range(1, dim):
        diagonal = np.arange(m)
        scale = math.sqrt(2.0 / (m * (m + 1.0)))
        basis[index, diagonal, diagonal] = scale
        basis[index, m, m] = -m * scale
        index += 1
    if normalized:
        basis /= math.sqrt(2.0)
    return basis


def token_coordinates(token: str, size: int) -> np.ndarray:
    # Keep the existing 15-coordinate encoding for two qubits. SHAKE extends
    # the deterministic stream for larger Hilbert spaces without reusing bytes.
    payload = token.encode("utf-8")
    digest = (
        hashlib.sha256(payload).digest()[:30]
        if size == 15
        else hashlib.shake_256(payload).digest(2 * size)
    )
    raw = np.frombuffer(digest, dtype="<u2").astype(np.float64)
    coords = raw / 32767.5 - 1.0
    return coords / max(float(np.linalg.norm(coords)), 1e-12)


def reference_ket(dim: int) -> np.ndarray:
    state = np.zeros(dim, dtype=np.complex128)
    state[0] = 1
    return state


def admit_tokens(encoder, count: int, copies: int = 8) -> None:
    dim = encoder.dim
    require_bytes(
        8 * encoder.generators.nbytes + copies * 16 * dim**2 * count,
        encoder._budget,
        "Dense token states",
    )


def _su4_basis() -> np.ndarray:
    """15 orthonormal traceless Hermitian generators of su(4)."""
    paulis = [
        np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    ]
    gens = []
    for i in range(4):
        for j in range(4):
            if i == 0 and j == 0:
                continue
            gens.append(np.kron(paulis[i], paulis[j]) / 2.0)
    return np.stack(gens, axis=0)
