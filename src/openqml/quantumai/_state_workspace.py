"""Memory admission and normalized MPS operations for state-weight learning."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import wraps

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..sim._mps import _mps_add, _mps_compress, mps_factorization_device, mps_inner_product

# Include per-site ndarray/list bookkeeping, not just the complex amplitudes.
_SITE_OVERHEAD = 256


def state_bytes(sites: Sequence[np.ndarray]) -> int:
    return sum(site.nbytes + _SITE_OVERHEAD for site in sites)


def require_bytes(required: int, budget: int, operation: str) -> None:
    if required > budget:
        # Exception formatting must not hit Python's integer-to-decimal
        # conversion limit on exponentially large rejected allocations.
        try:
            estimate = f"{required:,}"
        except ValueError:
            estimate = f"at least 2**{required.bit_length() - 1}"
        raise ResourceError(
            f"{operation} requires an estimated {estimate} bytes; "
            f"the quantum-state memory budget is {budget:,} bytes."
        )


def budget_bytes(max_memory_mb: float | None) -> int:
    return resolve_memory_budget_bytes(max_memory_mb)


def scale_state(sites: list[np.ndarray], factor: complex) -> list[np.ndarray]:
    # All callers use functional updates; only the first tensor needs a copy.
    return [sites[0] * factor, *sites[1:]]


def normalize_state(sites: list[np.ndarray], *, canonical_last: bool = False) -> list[np.ndarray]:
    if canonical_last:
        norm = float(np.linalg.norm(sites[-1]))
        if not math.isfinite(norm) or norm <= 1e-15:
            raise ValidationError("Cannot normalize a zero or non-finite quantum state.")
        return [*sites[:-1], sites[-1] / norm]
    norm = float(mps_inner_product(sites, sites).real)
    if not math.isfinite(norm) or norm <= 1e-30:
        raise ValidationError("Cannot normalize a zero or non-finite quantum state.")
    return scale_state(sites, 1.0 / math.sqrt(norm))


def coherent_sum(
    a: list[np.ndarray],
    b: list[np.ndarray],
    coeff_a: complex,
    coeff_b: complex,
    *,
    max_bond: int | None,
    tolerance: float,
    budget: int,
    resident: int,
) -> list[np.ndarray]:
    """Form and compress a normalized coherent sum, never materializing 2**n."""
    if len(a) != len(b) or not a:
        raise ValidationError("Coherent states must share a nonempty register.")
    if coeff_b == 0:
        return normalize_state(scale_state(a, coeff_a))
    if coeff_a == 0:
        return normalize_state(scale_state(b, coeff_b))
    n = len(a)
    # Size the direct sum from the actual ranks, before creating any block.
    total = 0
    largest = 0
    dimension = 1
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        left = 1 if i == 0 else x.shape[0] + y.shape[0]
        right = 1 if i == n - 1 else x.shape[2] + y.shape[2]
        size = 32 * left * right
        total += size + _SITE_OVERHEAD
        largest = max(largest, size)
        dimension = max(dimension, left, right)
    # QR/SVD sweeps hold copies and LAPACK work arrays concurrently.
    require_bytes(resident + 3 * total + 24 * largest, budget, "MPS coherent update")
    combined = _mps_add(scale_state(a, coeff_a), scale_state(b, coeff_b))
    compressed = _mps_compress(
        combined, dimension if max_bond is None else min(max_bond, dimension), tolerance
    )
    return normalize_state(compressed, canonical_last=True)


def state_factorization(method):
    """Apply the configured local factorization device to state operations."""

    @wraps(method)
    def run(self, *args, **kwargs):
        cfg = self.config if hasattr(self.config, "factorization_device") else self.config.input
        if cfg.factorization_device == "cpu":
            return method(self, *args, **kwargs)
        with mps_factorization_device(cfg.factorization_device):
            return method(self, *args, **kwargs)

    return run
