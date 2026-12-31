"""Canonical MPS operations shared by adaptive quantum-state trajectories."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ._mps import (
    _admit_mps_sites,
    _apply_canonical_local,
    _move_center,
    _mps_live_bytes,
    _svd_gesdd,
    _validate_mps_truncation_params,
)
from .dense import _FIXED
from .tensor_train import TensorTrainState, tt_from_dense


def dense_fits(width: int, budget: int, *, copies: int) -> bool:
    """Admission without forming a potentially enormous Python integer."""
    return budget > 0 and width < (budget // (16 * copies)).bit_length()


class MPSTrajectory:
    """Mutable, normalized qubit MPS with a tracked orthogonality center.

    The simulator owns its working cores. All updates use the shared C99/MPS
    local kernels and factorization context. A requested rank cap never silently
    violates the requested per-split discarded-weight tolerance.
    """

    def __init__(
        self,
        width: int,
        budget: int,
        *,
        initial: np.ndarray | TensorTrainState | None = None,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = None,
    ):
        self.width = integer(width, "width", 1)
        self.budget = budget
        self.cap = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        _, self.tolerance = _validate_mps_truncation_params(1, max_discarded_weight)
        if 1024 * width > budget:
            raise ResourceError("MPS trajectory site storage exceeds memory.")
        if initial is None:
            cores = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(width)]
        elif isinstance(initial, TensorTrainState):
            if initial.n_sites != width or any(d != 2 for d in initial.phys_dims):
                raise ValidationError("Initial MPS must match the qubit register.")
            cores = initial.cores
        else:
            if not dense_fits(width, budget, copies=8):
                raise ResourceError("Dense initial-state factorization exceeds memory.")
            vec = np.asarray(initial, dtype=np.complex128)
            if vec.shape != (1 << width,) or not np.isfinite(vec).all():
                raise ValidationError("Initial state must be a finite qubit statevector.")
            cores = tt_from_dense(vec, cutoff=0.0).cores
        _admit_mps_sites(cores, budget)
        if self.cap is not None and any(max(c.shape[0], c.shape[2]) > self.cap for c in cores):
            raise ValidationError("Initial MPS exceeds max_bond_dimension.")
        self.sites = [np.array(c, dtype=np.complex128, order="C", copy=True) for c in cores]
        self.center = width - 1
        self.discarded_weight = 0.0
        self._move(0)
        norm = float(np.linalg.norm(self.sites[0]))
        if not math.isfinite(norm) or norm <= 0:
            raise ValidationError("Initial state must have finite nonzero norm.")
        self.sites[0] /= norm

    def _move(self, target: int) -> None:
        self._workspace()
        _move_center(self.sites, self.center, target)
        self.center = target

    def _workspace(self) -> None:
        if (
            _mps_live_bytes(self.sites) + 1024 * max(s.shape[0] * s.shape[2] for s in self.sites)
            > self.budget
        ):
            raise ResourceError("MPS trajectory canonical workspace exceeds memory.")

    def apply(self, wires: Sequence[int], matrix: np.ndarray) -> None:
        """Apply a unitary on one site or two sites, routing nonlocal pairs."""
        if len(wires) == 1 or (len(wires) == 2 and abs(wires[0] - wires[1]) == 1):
            self._local(tuple(wires), matrix)
            return
        if len(wires) != 2 or wires[0] == wires[1]:
            raise ValidationError("Expected one or two distinct MPS wires.")
        a, b = sorted(wires)
        if wires[0] != a:
            matrix = matrix.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        for q in range(b - 1, a, -1):
            self._local((q, q + 1), _FIXED["swap"])
        self._local((a, a + 1), matrix)
        for q in range(a + 1, b):
            self._local((q, q + 1), _FIXED["swap"])

    def _local(self, wires: tuple[int, ...], matrix: np.ndarray) -> None:
        self.center, loss = _apply_canonical_local(
            self.sites, wires, matrix, self.center, self.cap, self.tolerance, self.budget
        )
        # A cap is not permission to discard more weight than the caller requested.
        if loss > (0.0 if self.tolerance is None else self.tolerance) + 16 * np.finfo(float).eps:
            raise ResourceError("MPS trajectory bond cap cannot meet the discarded-weight limit.")
        self.discarded_weight += loss

    def measure_z(self, qubit: int, draw: float) -> int:
        """Sample and collapse using the canonical site's local Born probabilities."""
        self._move(qubit)
        core = self.sites[qubit]
        p = np.sum(np.abs(core) ** 2, axis=(0, 2))
        total = float(p.sum())
        if not math.isfinite(total) or total <= 0:
            raise NumericalError("MPS measurement has invalid probabilities.")
        outcome = int(draw >= p[0] / total)
        if p[outcome] <= 0:  # Only possible at a floating-point boundary.
            outcome = 1 - outcome
        collapsed = np.zeros_like(core)
        collapsed[:, outcome, :] = core[:, outcome, :] / math.sqrt(float(p[outcome]))
        self.sites[qubit] = collapsed
        return outcome

    def entropy(self, cut: int) -> float:
        """Schmidt entropy in bits, without expanding either side of the cut."""
        if not 0 <= cut <= self.width:
            raise ValidationError("MPS entropy cut must lie within the register.")
        if cut in (0, self.width):
            return 0.0
        self._move(cut - 1)
        site = self.sites[cut - 1]
        _, singular, _ = _svd_gesdd(site.reshape(-1, site.shape[-1]).copy())
        probs = singular**2
        probs /= probs.sum()
        positive = probs[probs > 0]
        return max(0.0, -float(np.sum(positive * np.log2(positive))))

    def state(self) -> TensorTrainState:
        """Return the owned MPS; the trajectory must not be reused afterward."""
        # The sum of per-split weights is not a certified global-state error.
        return TensorTrainState(self.sites)

    def dense(self) -> np.ndarray:
        """Expand only when the output and contraction intermediates fit."""
        available = self.budget - _mps_live_bytes(self.sites)
        # The largest intermediate can include a nontrivial virtual bond.
        prefix = 1
        for site in self.sites:
            if 64 * prefix * site.shape[1] * site.shape[2] > available:
                raise ResourceError("MPS trajectory dense output exceeds memory.")
            prefix *= site.shape[1]
        return self.state().to_dense()
