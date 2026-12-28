"""Terminal Z sampling on the measured cone of a zero-initialized circuit."""

from collections.abc import Mapping, Set

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir._structure import split_circuit
from ..ir.core import UNITARY_GATES, Circuit, _require_circuit, integer

_DIAGONAL = frozenset({"z", "s", "sdg", "t", "tdg", "p", "rz", "cz", "cp", "crz", "rzz"})
_PERMUTATIONS = frozenset({"x", "y", "cx", "cy", "ccx", "swap", "iswap", "cswap"})
_CONTROLLED = frozenset({"cx", "cy", "ccx", "ch", "crx", "cry"})


def measure_subset(circuit, qubits, options):
    """Lower the projection to ordinary measurements before choosing a backend."""
    _require_circuit(circuit)
    if options.get("classical_bits") is not None or circuit.has_classical_outputs:
        raise ValidationError("Use qubits for an unmeasured circuit or classical_bits for records.")
    if isinstance(qubits, (Set, Mapping, str, bytes, bytearray)):
        raise ValidationError("qubits must be an ordered sequence.")
    try:
        wires = iter(qubits)
    except TypeError as exc:
        raise ValidationError("qubits must be an ordered sequence.") from exc
    budget = get_compute_kernel()._prepare_budget(options.get("max_memory_mb", 256)).max_bytes
    seen = set()
    for i, value in enumerate(wires):
        q = integer(value, "qubit")
        if q >= circuit.num_qubits or q in seen:
            raise ValidationError("qubits must contain distinct indices within the register.")
        if 256 * (i + 1) > budget:
            raise ResourceError("Measurement layout exceeds max_memory_mb.")
        seen.add(q)
        circuit = circuit.measure(q, i)
    if not seen:
        raise ValidationError("Select at least one qubit.")
    return circuit, tuple(range(len(seen)))


def _cone(circuit, live, budget):
    """Move basis permutations past disjoint coherent gates and sample them classically."""
    coherent, gates, permutations = set(), [], []
    for op in reversed(circuit.operations):
        name, wires = op.name, op.qubits
        if name in {"measure", "classical_set", "barrier", "id"}:
            continue
        if live is not None and live.isdisjoint(wires):
            continue
        classical = coherent.isdisjoint(wires)
        if classical and name in _DIAGONAL:
            continue
        if classical and live is not None:
            if name in _CONTROLLED and wires[-1] not in live:
                continue
            if name == "cswap" and live.isdisjoint(wires[1:]):
                continue
        if classical and name in _PERMUTATIONS:
            permutations.append(op)
            budget -= 64 + 128 * len(wires)
        else:
            gates.append(op)
            coherent.update(wires)
            budget -= 512 + 512 * len(wires)
        if budget <= 0:
            raise ResourceError("Sampling cone exceeds max_memory_mb.")
        if live is not None:
            if classical and name in {"swap", "iswap"}:
                # A Z readout of one output needs only the opposite input.
                if (wires[0] in live) != (wires[1] in live):
                    live.symmetric_difference_update(wires)
            else:
                live.update(wires)
    gates.reverse()
    permutations.reverse()
    return split_circuit(Circuit(circuit.num_qubits, tuple(gates))), permutations, budget


def _extend(counts, probabilities, width, budget, rng):
    """Partition each occupied prefix without forming the product distribution."""
    p = probabilities / probabilities.sum()
    item_bytes = 160 + (width + 6) // 7
    budget -= len(counts) * item_bytes + 32 * len(p)
    if budget < item_bytes:
        raise ResourceError("Sample histogram exceeds max_memory_mb.")
    shift = len(p).bit_length() - 1
    if all(n == 1 for n in counts.values()) and len(counts) * (item_bytes + 32) <= budget:
        outcomes = rng.choice(len(p), size=len(counts), p=p)
        return {(prefix << shift) | int(i): 1 for prefix, i in zip(counts, outcomes, strict=True)}
    result = {}
    cdf = None
    for prefix, multiplicity in counts.items():
        if multiplicity == 1:
            if cdf is None:
                cdf = np.cumsum(p)
                cdf[-1] = 1.0
            outcome = int(cdf.searchsorted(rng.random(), side="right"))
            result[(prefix << shift) | outcome] = 1
        else:
            draws = rng.multinomial(multiplicity, p)
            indices = np.flatnonzero(draws)
            if (len(result) + len(indices)) * item_bytes > budget:
                raise ResourceError("Sample histogram exceeds max_memory_mb.")
            for index in indices:
                result[(prefix << shift) | int(index)] = int(draws[index])
        if len(result) * item_bytes > budget:
            raise ResourceError("Sample histogram exceeds max_memory_mb.")
    return result


def _apply_permutations(ones, permutations):
    for op in permutations:
        qs = op.qubits
        if op.name in {"swap", "iswap", "cswap"}:
            a, b = qs[-2:]
            if (len(qs) == 2 or qs[0] in ones) and ((a in ones) != (b in ones)):
                ones.symmetric_difference_update((a, b))
        elif all(q in ones for q in qs[:-1]):
            ones.symmetric_difference_update((qs[-1],))


def _extend_mps(counts, child, keep, width, remaining, rng, backend):
    """Join samples from a connected MPS block into the existing histogram."""
    # The prior histogram remains resident. Give each of the new histogram
    # and the streamed measurements its own bounded workspace.
    histogram = remaining // 2
    work = remaining - histogram
    item_bytes = 160 + (width + len(keep) + 6) // 7
    if histogram < item_bytes:
        raise ResourceError("MPS sample histogram exceeds max_memory_mb.")
    parents = iter(counts.items())
    prefix, multiplicity = next(parents)
    result = {}
    shift = len(keep)
    padding = (-shift) % 8
    for block in backend._sample_bits(child, keep, sum(counts.values()), rng, work):
        packed = np.packbits(block, axis=1, bitorder="big")
        for row in packed:
            if multiplicity == 0:
                prefix, multiplicity = next(parents)
            outcome = (prefix << shift) | (int.from_bytes(row, "big") >> padding)
            if outcome not in result and (len(result) + 1) * item_bytes > histogram:
                raise ResourceError("MPS sample histogram exceeds max_memory_mb.")
            result[outcome] = result.get(outcome, 0) + 1
            multiplicity -= 1
    return result


def sample_components(circuit, shots, options, classical_bits, *, mps=None, report_backend=False):
    """Return joint counts, or defer programs with effects to the density backend."""
    from .dense import statevector
    from .measurement import marginal_probabilities

    measured = False
    for op in circuit.operations:
        if op.name == "measure":
            measured = True
        elif op.name not in {"classical_set", "barrier"} and (
            measured or op.name not in UNITARY_GATES
        ):
            return None

    budget = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
    width = circuit.num_clbits if circuit.has_classical_outputs else circuit.num_qubits
    if classical_bits is not None:
        width = len(classical_bits)
    if 2 * width + 128 > budget:
        raise ResourceError("Count strings exceed max_memory_mb. Select fewer output bits.")
    records = None
    required = None
    if circuit.has_classical_outputs:
        positions = None if classical_bits is None else {c: i for i, c in enumerate(classical_bits)}
        records = {}
        for op in circuit.operations:
            if op.name in {"measure", "classical_set"}:
                c = op.clbits[0]
                i = c if positions is None else positions.get(c)
                if i is not None:
                    records[i] = (
                        op.qubits[0] if op.name == "measure" else str(int(op.params[0].constant))
                    )
        required = {q for q in records.values() if isinstance(q, int)}
        budget -= 256 * len(records)
    live = None if required is None else required.copy()
    components, permutations, budget = _cone(circuit, live, budget)
    if required is not None:
        for op in permutations:
            required.update(op.qubits)
    rng = np.random.default_rng(options.seed)
    counts, lanes = {0: shots}, []
    used_mps = mps is not None
    for wires, _, child in components:
        keep = [i for i, q in enumerate(wires) if required is None or q in required]
        if not keep:
            continue
        remaining = budget - len(counts) * (160 + (len(lanes) + 6) // 7)
        if remaining <= 0:
            raise ResourceError("Component sampling exceeds max_memory_mb.")
        probabilities = None
        if mps is None:
            try:
                state = statevector(child, backend="numpy", max_memory_mb=remaining / 2**20)
            except ResourceError:
                pass
            else:
                probabilities = np.abs(state) ** 2
                del state
        if probabilities is None:
            from ._mps import MPSBackend

            counts = _extend_mps(
                counts,
                child,
                keep,
                len(lanes),
                remaining,
                rng,
                mps if mps is not None else MPSBackend(layout="auto"),
            )
            used_mps = True
        else:
            if len(keep) != len(wires):
                probabilities = marginal_probabilities(probabilities, keep)
            counts = _extend(counts, probabilities, len(lanes) + len(keep), budget, rng)
            del probabilities
        lanes.extend(wires[i] for i in keep)

    budget -= len(counts) * (160 + (len(lanes) + 6) // 7)
    result = {}
    for prefix, multiplicity in counts.items():
        ones = {
            q
            for q, bit in zip(lanes, format(prefix, f"0{len(lanes)}b"), strict=False)
            if bit == "1"
        }
        _apply_permutations(ones, permutations)
        bits = bytearray(b"0") * width
        if records is None:
            for q in ones:
                bits[q] = ord("1")
        else:
            for i, value in records.items():
                if value == "1" or value in ones:
                    bits[i] = ord("1")
        key = bits.decode("ascii")
        if key not in result:
            budget -= width + 128
            if budget < width:
                raise ResourceError("Sample count strings exceed max_memory_mb.")
        result[key] = result.get(key, 0) + multiplicity
    return (result, "mps" if used_mps else "numpy") if report_backend else result
