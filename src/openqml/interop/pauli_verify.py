"""Tolerance-aware unitary compilation checks in the Hermitian Pauli basis."""

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES, PackedPaulis
from ..ir.core import Circuit, integer
from ..ir.observables import SparsePauliString
from ..ir.parameters import real
from ..sim import _rust
from ..sim._pauli_native import PackedPauliCircuit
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


def _normalize_wire_map(
    wire_map: Mapping[int, int] | Sequence[int] | None,
    width: int,
) -> dict[int, int] | None:
    """Return inverse map {physical_wire_in_compiled -> logical_wire_in_original}."""
    if wire_map is None:
        return None
    if isinstance(wire_map, Mapping):
        forward = {
            integer(k, "logical wire"): integer(v, "physical wire") for k, v in wire_map.items()
        }
    elif isinstance(wire_map, Sequence) and not isinstance(wire_map, (str, bytes)):
        if len(wire_map) != width:
            raise ValidationError("wire_map sequence length must equal the circuit width.")
        forward = {i: integer(v, "physical wire") for i, v in enumerate(wire_map)}
    else:
        raise ValidationError("wire_map must be a mapping or sequence of wire indices.")
    if set(forward.keys()) != set(range(width)) or set(forward.values()) != set(range(width)):
        raise ValidationError("wire_map must be a bijection over 0..num_qubits-1.")
    return {phys: log for log, phys in forward.items()}


def _remap_circuit_wires(circuit: Circuit, inverse_map: Mapping[int, int]) -> Circuit:
    remapped = tuple(
        replace(op, qubits=tuple(inverse_map[q] for q in op.qubits)) for op in circuit.operations
    )
    return Circuit(circuit.num_qubits, operations=remapped, global_phase=circuit.global_phase)


def _bind_if_needed(circuit: Circuit, bindings: Mapping[str, float] | None) -> Circuit:
    if not circuit.parameters:
        return circuit
    if bindings is None:
        raise ValidationError(
            "Approximate verification requires bound unitary IR circuits or explicit bindings."
        )
    if not isinstance(bindings, Mapping):
        raise ValidationError("bindings must be a mapping from parameter names to real values.")
    relevant = {name: real(bindings[name]) for name in circuit.parameters if name in bindings}
    if len(relevant) != len(circuit.parameters):
        missing = sorted(set(circuit.parameters) - set(relevant))
        raise ValidationError(f"Missing parameter bindings: {missing}.")
    return circuit.bind(relevant)


def _normalize_generators(
    generators: Sequence[tuple[int, str]] | None,
    width: int,
    active: list[int],
) -> tuple[list[tuple[int, str]], bool]:
    if generators is None:
        return [(q, axis) for q in active for axis in ("X", "Z")], True
    if (
        isinstance(generators, (str, bytes))
        or not isinstance(generators, Sequence)
        or not generators
    ):
        raise ValidationError(
            "generators must be a nonempty sequence of (wire, 'X'|'Y'|'Z') pairs."
        )
    parsed: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for item in generators:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValidationError("Each generator must be a (wire, axis) pair.")
        q = integer(item[0], "generator wire")
        axis = item[1]
        if not (0 <= q < width) or axis not in {"X", "Y", "Z"}:
            raise ValidationError(
                f"Invalid generator {(q, axis)!r}; expected wire in 0..{width - 1} and X/Y/Z."
            )
        pair = (q, axis)
        if pair not in seen:
            seen.add(pair)
            parsed.append(pair)
    complete = all((q, axis) in seen for q in active for axis in ("X", "Z"))
    return parsed, complete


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
    bindings: Mapping[str, float] | None = None,
    wire_map: Mapping[int, int] | Sequence[int] | None = None,
    generators: Sequence[tuple[int, str]] | None = None,
) -> PauliVerificationReport:
    """Check two unitary IR circuits, ignoring global phase.

    Supports optional parameter bindings, logical-to-physical wire_map
    remapping for routed circuits, and optional custom Pauli generator subsets.

    Let W = V†U. For each X/Z generator P the Pauli coefficient of P in
    W†PW equals 1 - 2 times the squared Pauli mass of W anticommuting with P.
    The maximum of these masses lower-bounds process infidelity and, when all
    active X/Z generators are checked, their sum upper-bounds it. Truncation
    intervals use the propagated normalized HS error. Floating-point roundoff
    is padded, not interval-arithmetic certified.
    """
    tol, cutoff, margin = real(tolerance), real(tau), real(roundoff_margin)
    limit = integer(max_terms, "max_terms", 1)
    work_limit = integer(max_work, "max_work", 1)
    if not 0 <= tol <= 1 or cutoff < 0 or margin < 0:
        raise ValidationError("Require tolerance in [0, 1] and nonnegative cutoff and margin.")
    for circuit in (original, compiled):
        if not isinstance(circuit, Circuit) or circuit.has_effects:
            raise ValidationError("Approximate verification requires unitary IR circuits.")
    original = _bind_if_needed(original, bindings)
    compiled = _bind_if_needed(compiled, bindings)
    for circuit in (original, compiled):
        if any(op.name not in _SUPPORTED_GATES | {"id", "barrier"} for op in circuit.operations):
            raise ValidationError("Circuit contains a gate unsupported by Pauli propagation.")
    if original.num_qubits != compiled.num_qubits:
        raise ValidationError("Circuit widths must match.")
    width = original.num_qubits
    inverse_map = _normalize_wire_map(wire_map, width)
    if inverse_map is not None:
        compiled = _remap_circuit_wires(compiled, inverse_map)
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
    gen_list, complete_cover = _normalize_generators(generators, width, active)
    total = len(gen_list)
    if not active:
        return PauliVerificationReport("accepted", 0.0, 0.0, tol, 0, 0, 0)
    miter = Circuit(width, operations=a).compose(Circuit(width, operations=b).inverse())
    if any(op.name not in _SUPPORTED_GATES | {"id", "barrier"} for op in miter.operations):
        raise ValidationError("Inverse lowering produced an unsupported Pauli gate.")
    if generators is None and all(op.name in CLIFFORD_GATES for op in miter.operations):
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
    kernel = get_compute_kernel()
    program = None
    pending = deque()
    if total >= 16 and _rust.propagation_kernel() is not None:
        program = PackedPauliCircuit.compile(miter, (q for q, _ in gen_list))
    if program is not None:
        setup = program.steps.nbytes + program.gates.nbytes + 24 * len(program.gates)
        setup += 64 * (16 * program.blocks + 32)
        slots = program.scratch_slots(kernel._prepare_budget(max_memory_mb).max_bytes - setup)
        if slots < min(3 * limit, max(3, 3 * (work_limit // max(1, len(miter.operations))))):
            raise ResourceError("Pauli verification workspace exceeds max_memory_mb.")
        angles = program.angles({})
    else:
        words = (width + 63) // 64
        kernel.admit(16 * limit * (8 + 2 * words) + 16 * (len(a) + len(b)), max_memory_mb)
    lower = upper = 0.0
    checked = peak = work = 0
    ops = max(1, len(miter.operations))
    for q, axis in gen_list:
        if work + ops > work_limit:
            return PauliVerificationReport("inconclusive", lower, 1.0, tol, checked, total, peak)
        affordable = (work_limit - work) // ops
        term_cap = min(limit, affordable)
        if program is None:
            plan = PauliPropagationPlan(
                miter,
                SparsePauliString(width, ((q, axis),)),
                tau=cutoff,
                w_max=None,
                max_terms=term_cap,
                max_memory_mb=max_memory_mb,
            )
            coefficient, truncation, terms = plan.generator_overlap()
        else:
            if not pending:
                # Reserve the worst-case peak of each preceding generator.
                # This preserves the sequential work cap and report order.
                count = min(64, total - checked, 1 + (affordable - term_cap) // (3 * term_cap))
                keys = [
                    (1 << wire if p != "Z" else 0, 1 << wire if p != "X" else 0)
                    for wire, p in gen_list[checked : checked + count]
                ]
                estimates = _rust.propagate_pauli(
                    program.words(keys),
                    np.ones(count),
                    np.arange(count + 1, dtype=np.uintp),
                    program,
                    angles,
                    tau=cutoff,
                    weight=None,
                    limit=term_cap,
                    slots=slots,
                    overlap=True,
                )
                pending.extend(
                    zip(
                        estimates["expectation"].tolist(),
                        estimates["hs"].tolist(),
                        estimates["peak"].tolist(),
                        strict=True,
                    )
                )
            coefficient, truncation, terms = pending.popleft()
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
            return PauliVerificationReport("inconclusive", lower, 1.0, tol, checked, total, peak)
    if not complete_cover:
        upper = 1.0
    else:
        upper = max(lower, upper)
    status = "accepted" if upper <= tol else "inconclusive"
    return PauliVerificationReport(status, lower, upper, tol, checked, total, peak)
