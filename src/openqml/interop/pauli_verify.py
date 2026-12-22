"""Tolerance-aware unitary compilation checks in the Hermitian Pauli basis."""

import math
from dataclasses import dataclass

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES, PackedPaulis
from ..ir.core import Circuit, integer
from ..ir.observables import SparsePauliString
from ..ir.parameters import real
from ..sim.pauli_prop import _SUPPORTED_GATES, PauliPropagationPlan


@dataclass(frozen=True)
class PauliVerificationReport:
    """Bounds on 1 - |Tr(V†U)/2**n|², not diamond or operator distance."""

    status: str
    lower_infidelity: float
    upper_infidelity: float
    tolerance: float
    checked_generators: int
    total_generators: int
    peak_terms: int


def verify_approximate(
    original: Circuit,
    compiled: Circuit,
    *,
    tolerance: float = 1e-6,
    tau: float = 1e-8,
    max_terms: int = 4096,
    max_memory_mb: float = 256,
    max_work: int = 100_000_000,
    roundoff_margin: float = 1e-12,
) -> PauliVerificationReport:
    """Check two bound unitary IR circuits, ignoring global phase.

    Let W = V†U. For each X/Z generator P the Pauli coefficient of P in
    W†PW equals 1 - 2 times the squared Pauli mass of W anticommuting with P.
    The maximum of these masses lower-bounds process infidelity and their sum
    upper-bounds it. Truncation intervals use the propagated normalized HS
    error. Floating-point roundoff is padded, not interval-arithmetic certified.
    """
    tol, cutoff, margin = real(tolerance), real(tau), real(roundoff_margin)
    limit = integer(max_terms, "max_terms", 1)
    work_limit = integer(max_work, "max_work", 1)
    if not 0 <= tol <= 1 or cutoff < 0 or margin < 0:
        raise ValidationError("Require tolerance in [0, 1] and nonnegative cutoff and margin.")
    for circuit in (original, compiled):
        if not isinstance(circuit, Circuit) or circuit.has_effects or circuit.parameters:
            raise ValidationError("Approximate verification requires bound unitary IR circuits.")
        if any(op.name not in _SUPPORTED_GATES | {"id", "barrier"} for op in circuit.operations):
            raise ValidationError("Circuit contains a gate unsupported by Pauli propagation.")
    if original.num_qubits != compiled.num_qubits:
        raise ValidationError("Circuit widths must match.")
    a = tuple(op for op in original.operations if op.name not in {"id", "barrier"})
    b = tuple(op for op in compiled.operations if op.name not in {"id", "barrier"})
    # Equal prefixes and suffixes preserve process infidelity under conjugation.
    lo, hi = 0, min(len(a), len(b))
    while lo < hi and a[lo] == b[lo]:
        lo += 1
    tail = 0
    while tail < hi - lo and a[len(a) - tail - 1] == b[len(b) - tail - 1]:
        tail += 1
    a, b = a[lo : len(a) - tail], b[lo : len(b) - tail]
    active = sorted({q for op in a + b for q in op.qubits})
    total = 2 * len(active)
    if total == 0:
        return PauliVerificationReport("accepted", 0.0, 0.0, tol, 0, 0, 0)
    width = original.num_qubits
    # Python fallback dictionaries and the native multi-word branching scratch
    # both scale with the number of retained Pauli words, not 2**width.
    words = (width + 63) // 64
    get_compute_kernel().admit(
        16 * limit * (8 + 2 * words) + 16 * (len(a) + len(b)),
        max_memory_mb,
    )
    miter = Circuit(width, operations=a).compose(Circuit(width, operations=b).inverse())
    if any(op.name not in _SUPPORTED_GATES | {"id", "barrier"} for op in miter.operations):
        raise ValidationError("Inverse lowering produced an unsupported Pauli gate.")
    if all(op.name in CLIFFORD_GATES for op in miter.operations):
        # Defer all Clifford actions to one bit-packed generator tableau.
        # Compact columns are indexed only by active wires.
        words = (total + 63) // 64
        get_compute_kernel().admit(4 * len(active) * words, max_memory_mb)
        if len(miter.operations) * words > work_limit:
            return PauliVerificationReport("inconclusive", 0.0, 1.0, tol, 0, total, 0)
        tableau = PackedPaulis()
        initial = {q: (1 << (2 * i), 1 << (2 * i + 1)) for i, q in enumerate(active)}
        tableau.columns = dict(initial)
        for op in reversed(miter.operations):
            tableau.apply(op.name, op.qubits, inverse=True)
        different = 0
        for q, (x, z) in initial.items():
            xp, zp = tableau.columns.get(q, (0, 0))
            different |= (x ^ xp) | (z ^ zp)
        flipped = tableau.sign & ~different
        lower = 1.0 if flipped else 0.5 if different else 0.0
        upper = min(1.0, flipped.bit_count() + 0.5 * different.bit_count())
        status = "accepted" if upper <= tol else "rejected" if lower > tol else "inconclusive"
        return PauliVerificationReport(status, lower, upper, tol, total, total, 1)
    lower = upper = 0.0
    checked = peak = work = 0
    ops = max(1, len(miter.operations))
    for q in active:
        for axis in ("X", "Z"):
            if work + ops > work_limit:
                return PauliVerificationReport(
                    "inconclusive", lower, 1.0, tol, checked, total, peak
                )
            plan = PauliPropagationPlan(
                miter,
                SparsePauliString(width, ((q, axis),)),
                tau=cutoff,
                w_max=None,
                max_terms=min(limit, max(1, (work_limit - work) // ops)),
            )
            coefficient, truncation, terms = plan.generator_overlap()
            if not math.isfinite(coefficient) or not math.isfinite(truncation):
                raise ResourceError("Nonfinite Pauli propagation result.")
            error = truncation + margin * ops
            lower = max(lower, max(0.0, min(1.0, (1 - coefficient - error) / 2)))
            upper = min(1.0, upper + max(0.0, (1 - coefficient + error) / 2))
            checked += 1
            peak = max(peak, terms)
            work += ops * max(1, terms)
            if lower > tol:
                return PauliVerificationReport("rejected", lower, 1.0, tol, checked, total, peak)
            if work > work_limit:
                return PauliVerificationReport(
                    "inconclusive", lower, 1.0, tol, checked, total, peak
                )
    upper = max(lower, upper)
    status = "accepted" if upper <= tol else "inconclusive"
    return PauliVerificationReport(status, lower, upper, tol, checked, total, peak)
